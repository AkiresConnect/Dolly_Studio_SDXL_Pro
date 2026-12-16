"""Downloads com progresso, retomada HTTP e verificação dos pesos SDXL."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import os
import shutil
import threading
import time

import requests
from safetensors import safe_open

_ctx = threading.local()


@contextmanager
def monitor(cancel, notify):
    _ctx.job = cancel, notify
    try:
        yield
    finally:
        _ctx.job = None


def report(message=None, fraction=None):
    job = getattr(_ctx, "job", None)
    if job:
        cancel, notify = job
        if cancel.is_set():
            raise InterruptedError("Carga cancelada. Os downloads parciais ficam disponíveis para retomada.")
        if message:
            notify(message, fraction)


def _check_weights(path):
    with safe_open(str(path), framework="pt", device="cpu") as f:
        if not f.keys():
            raise ValueError("Arquivo sem pesos.")


def fetch(url, target, label, size=0, digest=None, headers=None):
    target = Path(target)
    target.parent.mkdir(exist_ok=True, parents=True)
    part = target.with_name(target.name + ".part")
    weights = target.suffix == ".safetensors"
    if target.exists() and (not size or target.stat().st_size == size):
        try:
            if weights:
                _check_weights(target)
            return
        except Exception:
            report(f"Cache inválido · {label}")
    for attempt in range(3):
        report(f"Conectando · {label} · tentativa {attempt+1}/3")
        offset = part.stat().st_size if part.exists() else 0
        if size and offset >= size:
            offset = 0
        opts = {"Accept-Encoding": "identity", **(headers or {})}
        if offset:
            opts["Range"] = f"bytes={offset}-"
        try:
            with requests.get(url, headers=opts, stream=True, timeout=(10, 30)) as r:
                if r.status_code == 416 and offset:
                    part.unlink(missing_ok=True)
                    continue
                if r.status_code in (401, 403, 404):
                    raise ValueError(f"{label} · HTTP {r.status_code}. Confira o link e o acesso ao modelo.")
                r.raise_for_status()
                if r.status_code != 206:
                    offset = 0
                elif not r.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError(f"{label} · intervalo de download incorreto.")
                length = int(r.headers.get("Content-Length", 0))
                total = size or (offset + length if length else 0)
                if total and shutil.disk_usage(target.parent).free < total - offset:
                    raise ValueError(f"Espaço insuficiente para {label}. Libere disco e tente novamente.")
                start = last = time.monotonic()
                current = offset
                with part.open("ab" if offset else "wb") as fh:
                    for chunk in r.iter_content(1024 * 1024):
                        report()
                        fh.write(chunk)
                        current += len(chunk)
                        now = time.monotonic()
                        if now - last >= .65 or current == total:
                            last = now
                            rate = (current-offset) / max(now-start, .01) / 1e6
                            amount = f"{current/1e6:.1f}" + (f" / {total/1e6:.1f}" if total else "")
                            report(f"{label} · {amount} MB · {rate:.1f} MB/s", current/total if total else None)
                if total and current != total:
                    raise requests.ConnectionError("tamanho incompleto")
            if digest:
                report(f"Conferindo integridade · {label}")
                h = hashlib.sha256()
                with part.open("rb") as fh:
                    for block in iter(lambda: fh.read(8*1024**2), b""):
                        report()
                        h.update(block)
                if h.hexdigest() != digest:
                    part.unlink(missing_ok=True)
                    raise requests.ConnectionError("SHA-256 divergente")
            if weights:
                try:
                    _check_weights(part)
                except Exception as exc:
                    part.unlink(missing_ok=True)
                    raise ValueError(f"{label} · arquivo inválido. Use um link direto Safetensors.") from exc
            os.replace(part, target)
            return
        except requests.RequestException as exc:
            if attempt == 2:
                raise RuntimeError(f"{label} · falha após três tentativas ({type(exc).__name__}). "
                                   "Gere novamente para retomar o download.") from None
            report(f"Conexão interrompida · retomando {label}")
            time.sleep(1 + attempt)
    raise RuntimeError(f"Não foi possível retomar {label}.")


def prepare_repo(repo, cache):
    """Baixa só uma variante de cada componente dos modelos internos."""
    folder = Path(cache) / "sdxl" / repo.replace("/", "--")
    marker = folder / ".ready.json"
    if marker.exists():
        data = json.loads(marker.read_text(encoding="utf-8"))
        if all((folder/k).exists() and (folder/k).stat().st_size == v for k,v in data.items()):
            report("Modelo em cache · carregando componentes locais")
            return str(folder)
    report(f"Consultando arquivos · {repo}")
    resp = requests.get(f"https://huggingface.co/api/models/{repo}", params={"blobs":"true"}, timeout=(10, 25))
    resp.raise_for_status()
    info = resp.json()
    files = {i["rfilename"]: i for i in info["siblings"]}
    desired = {"model_index.json", "scheduler/scheduler_config.json"}
    for name in ("tokenizer", "tokenizer_2"):
        desired.update(f"{name}/{item}" for item in ("merges.txt", "vocab.json", "tokenizer_config.json", "special_tokens_map.json"))
    plan = [(f, f) for f in sorted(desired)]
    for module in ("text_encoder", "text_encoder_2", "vae", "unet"):
        cfg = f"{module}/config.json"
        stem = "model" if module.startswith("text") else "diffusion_pytorch_model"
        dst = f"{module}/{stem}.safetensors"
        half = f"{module}/{stem}.fp16.safetensors"
        plan.extend([(cfg, cfg), (half if half in files else dst, dst)])
    manifest = {}
    for i, (src, dst) in enumerate(plan, 1):
        if src not in files:
            raise ValueError(f"{repo} · componente ausente: {src}")
        item = files[src]
        label = f"{i}/{len(plan)} · {src.split('/')[0]}"
        report(f"Preparando {label}")
        fetch(f"https://huggingface.co/{repo}/resolve/{info['sha']}/{src}",
              folder / dst, label, item["size"], (item.get("lfs") or {}).get("sha256"))
        manifest[dst] = item["size"]
    marker.write_text(json.dumps(manifest), encoding="utf-8")
    return str(folder)
