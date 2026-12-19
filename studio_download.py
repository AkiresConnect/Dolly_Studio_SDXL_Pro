"""Downloads com progresso, retomada HTTP, verificação de pesos — SDXL + Vídeo."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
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
            raise InterruptedError("Carga cancelada. Downloads parciais ficam para retomada.")
        if message:
            notify(message, fraction)


def _check_weights(path):
    with safe_open(str(path), framework="pt", device="cpu") as f:
        if not f.keys(): raise ValueError("Arquivo sem pesos.")


_locks = {}
_lock_guard = threading.Lock()


@contextmanager
def resource_lock(key):
    with _lock_guard:
        lock = _locks.setdefault(str(key), threading.RLock())
    while not lock.acquire(timeout=.4):
        report("Aguardando transferência em andamento")
    try:
        yield
    finally:
        lock.release()


def fetch(url, target, label, size=0, digest=None, headers=None, client=requests):
    with resource_lock(target):
        _fetch(url, target, label, size, digest, headers, client)


def _fetch(url, target, label, size, digest, headers, client):
    target = Path(target)
    target.parent.mkdir(exist_ok=True, parents=True)
    part = target.with_name(target.name + ".part")
    weights = target.suffix == ".safetensors"
    if target.exists() and (not size or target.stat().st_size == size):
        try:
            if weights: _check_weights(target)
            return
        except Exception:
            report(f"Cache inválido · {label}")
    for attempt in range(3):
        report(f"Conectando · {label} · tentativa {attempt+1}/3")
        offset = part.stat().st_size if part.exists() else 0
        if size and offset >= size: offset = 0
        opts = {"Accept-Encoding": "identity", **(headers or {})}
        if offset: opts["Range"] = f"bytes={offset}-"
        try:
            checksum = hashlib.sha256() if digest else None
            if checksum and offset:
                report(f"Verificando trecho parcial · {label}")
                with part.open("rb") as previous:
                    for block in iter(lambda: previous.read(8 * 1024**2), b""):
                        report()
                        checksum.update(block)
            with client.get(url, headers=opts, stream=True, timeout=(10, 30)) as r:
                if r.status_code == 416 and offset:
                    part.unlink(missing_ok=True)
                    continue
                if r.status_code in (401, 403, 404):
                    raise ValueError(f"{label} · HTTP {r.status_code}. Confira link e acesso.")
                r.raise_for_status()
                if r.status_code != 206:
                    offset = 0
                    checksum = hashlib.sha256() if digest else None
                elif not r.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError(f"{label} · intervalo incorreto.")
                length = int(r.headers.get("Content-Length", 0))
                total = size or (offset + length if length else 0)
                if total and shutil.disk_usage(target.parent).free < total - offset:
                    raise ValueError(f"Espaço insuficiente para {label}.")
                start = last = time.monotonic()
                current = offset
                with part.open("ab" if offset else "wb") as fh:
                    for chunk in r.iter_content(1024 * 1024):
                        report()
                        if checksum: checksum.update(chunk)
                        fh.write(chunk)
                        current += len(chunk)
                        now = time.monotonic()
                        if now - last >= .65 or current == total:
                            last = now
                            rate = (current - offset) / max(now - start, .01) / 1e6
                            amount = f"{current/1e6:.1f}" + (f" / {total/1e6:.1f}" if total else "")
                            report(f"{label} · {amount} MB · {rate:.1f} MB/s", current/total if total else None)
                if total and current != total:
                    raise requests.ConnectionError("tamanho incompleto")
            if checksum:
                report(f"Conferindo integridade · {label}")
                if checksum.hexdigest() != digest:
                    part.unlink(missing_ok=True)
                    raise requests.ConnectionError("SHA-256 divergente")
            if weights:
                try: _check_weights(part)
                except Exception as exc:
                    part.unlink(missing_ok=True)
                    raise ValueError(f"{label} · arquivo inválido. Use link direto Safetensors.") from exc
            report()
            os.replace(part, target)
            return
        except requests.RequestException as exc:
            if attempt == 2:
                raise RuntimeError(f"{label} · falha após 3 tentativas ({type(exc).__name__}).") from None
            report(f"Conexão interrompida · retomando {label}")
            time.sleep(1 + attempt)
    raise RuntimeError(f"Não foi possível retomar {label}.")


def repo_folder(repo, cache):
    return Path(cache) / "sdxl" / repo.replace("/", "--")


def generic_repo_folder(repo, cache, subdir="hub"):
    return Path(cache) / subdir / repo.replace("/", "--")


def repo_ready(folder):
    marker = Path(folder) / ".ready.json"
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
        return bool(data) and all((Path(folder)/k).stat().st_size == v for k,v in data.items())
    except (OSError, ValueError, AttributeError):
        return False


def prepare_repo(repo, cache):
    folder = repo_folder(repo, cache)
    with resource_lock(folder), requests.Session() as session:
        return _prepare_repo(repo, folder, session)


def prepare_generic_repo(repo, cache, subdir="hub", exclude_prefixes=()):
    """Pré-baixa repositórios Diffusers modernos (DiT de Imagem ou Modelos de Vídeo) com retomada HTTP."""
    folder = generic_repo_folder(repo, cache, subdir=subdir)
    with resource_lock(folder), requests.Session() as session:
        return _prepare_generic_repo(repo, folder, session, tuple(exclude_prefixes or ()))


def _hf_headers():
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def _prepare_generic_repo(repo, folder, session, exclude_prefixes=()):
    from concurrent.futures import as_completed

    marker = folder / ".ready.json"
    if repo_ready(folder):
        report("Modelo em cache · componentes locais")
        return str(folder)

    headers = _hf_headers()
    report(f"Consultando arquivos · {repo}")
    resp = session.get(
        f"https://huggingface.co/api/models/{repo}",
        params={"blobs": "true"},
        headers=headers,
        timeout=(10, 30),
    )
    resp.raise_for_status()
    info = resp.json()
    siblings = info.get("siblings") or []

    skip_Prefixes = (
        ".git",
        "assets/",
        "images/",
        "examples/",
        "scripts/",
        "docs/",
        *exclude_prefixes,
    )
    skip_exts = (".md", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".pdf", ".svg")
    valid_exts = (".json", ".txt", ".model", ".tiktoken", ".yaml", ".yml", ".py", ".safetensors")

    all_names = {s["rfilename"] for s in siblings}
    plan = []
    manifest = {}
    for item in siblings:
        rfile = item["rfilename"]
        low = rfile.lower()
        if rfile.startswith(skip_Prefixes) or low.endswith(skip_exts) or rfile == ".gitattributes":
            continue
        if not low.endswith(valid_exts):
            continue
        # Se existir variante .fp16.safetensors equivalente na mesma pasta, evita duplicar fp32
        if low.endswith(".safetensors") and not low.endswith(".fp16.safetensors"):
            fp16_alt = rfile[:-12] + ".fp16.safetensors"
            if fp16_alt in all_names:
                continue
        size = int(item.get("size") or 0)
        plan.append((rfile, size, (item.get("lfs") or {}).get("sha256")))
        manifest[rfile] = size

    if not plan:
        raise ValueError(f"{repo} · nenhum componente compatível encontrado.")

    rev = info.get("sha") or "main"

    def transfer(rfile, size, digest, connection):
        label = rfile.split("/")[0]
        fetch(
            f"https://huggingface.co/{repo}/resolve/{rev}/{rfile}",
            folder / rfile,
            label,
            size,
            digest,
            headers=headers,
            client=connection,
        )

    for rfile, size, digest in plan:
        if not rfile.endswith(".safetensors"):
            report(f"Configuração · {rfile}")
            transfer(rfile, size, digest, session)

    job = getattr(_ctx, "job", None)
    abort = threading.Event()
    progress_lock = threading.Lock()
    amounts = {}
    big = sorted([p for p in plan if p[0].endswith(".safetensors")], key=lambda p: -p[1])
    total = max(sum(p[1] for p in big), 1)

    def download_one(rfile, size, digest):
        def notify(msg, fraction):
            if abort.is_set():
                raise InterruptedError("Outra transferência falhou.")
            if not job:
                return
            with progress_lock:
                if fraction is not None:
                    amounts[rfile] = size * fraction
                done = sum(amounts.values())
                job[1](f"{done/1e9:.2f}/{total/1e9:.2f} GB · {msg}", done / total)

        cancel = job[0] if job else abort
        with monitor(cancel, notify), requests.Session() as connection:
            report(f"Baixando {rfile.split('/')[0]}")
            transfer(rfile, size, digest, connection)
            report(f"{rfile.split('/')[0]} pronto", 1)

    if big:
        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks = [pool.submit(download_one, rf, sz, dg) for rf, sz, dg in big]
            try:
                for future in as_completed(tasks):
                    future.result()
            finally:
                abort.set()

    folder.mkdir(parents=True, exist_ok=True)
    temp = marker.with_suffix(".tmp")
    temp.write_text(json.dumps(manifest), encoding="utf-8")
    os.replace(temp, marker)
    return str(folder)


def _prepare_repo(repo, folder, session):
    marker = folder / ".ready.json"
    if repo_ready(folder):
        report("Modelo em cache · componentes locais")
        return str(folder)
    report(f"Consultando arquivos · {repo}")
    resp = session.get(f"https://huggingface.co/api/models/{repo}", params={"blobs":"true"}, timeout=(10, 25))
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
    for src, dst in plan:
        if src not in files:
            raise ValueError(f"{repo} · componente ausente: {src}")
        manifest[dst] = files[src]["size"]
    def transfer(src, dst, connection):
        item = files[src]
        label = src.split("/")[0]
        fetch(f"https://huggingface.co/{repo}/resolve/{info['sha']}/{src}", folder / dst, label, item["size"], (item.get("lfs") or {}).get("sha256"), client=connection)
    for src, dst in plan:
        if not dst.endswith(".safetensors"):
            report(f"Configuração · {src}")
            transfer(src, dst, session)
    job = getattr(_ctx, "job", None)
    abort = threading.Event()
    progress_lock = threading.Lock()
    amounts = {}
    big = sorted([(src,dst) for src,dst in plan if dst.endswith(".safetensors")], key=lambda pair: -manifest[pair[1]])
    total = sum(manifest[dst] for _,dst in big)
    def download_one(src, dst):
        def notify(msg, fraction):
            if abort.is_set(): raise InterruptedError("Outra transferência falhou.")
            if not job: return
            with progress_lock:
                if fraction is not None: amounts[dst] = manifest[dst] * fraction
                done = sum(amounts.values())
                job[1](f"{done/1e9:.2f}/{total/1e9:.2f} GB no modelo · {msg}", done/total)
        cancel = job[0] if job else abort
        with monitor(cancel, notify), requests.Session() as connection:
            report(f"Preparando {src.split('/')[0]}")
            transfer(src, dst, connection)
            report(f"{src.split('/')[0]} pronto", 1)
    from concurrent.futures import as_completed
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(download_one, src, dst) for src,dst in big]
        try:
            for future in as_completed(tasks): future.result()
        finally:
            abort.set()
    temp = marker.with_suffix(".tmp")
    temp.write_text(json.dumps(manifest), encoding="utf-8")
    os.replace(temp, marker)
    return str(folder)


class DownloadQueue:
    """Fila de downloads por sessão — não altera engine nem ocupa fila Gradio."""
    def __init__(self):
        self.lock = threading.RLock()
        self.jobs = {}
        self.pending = Queue()
        self.worker = None

    def enqueue(self, key, name, callback):
        with self.lock:
            if self.busy(key): return False
            job = dict(name=name, state="Na fila", detail="", cancel=threading.Event(), start=None, end=None)
            self.jobs[key] = job
            self.pending.put((job, callback))
            if self.worker is None:
                self.worker = threading.Thread(target=self._work, daemon=True, name="dolly-download")
                self.worker.start()
            return True

    def busy(self, key=None):
        with self.lock:
            return any(j["end"] is None for k,j in self.jobs.items() if key is None or key == k)

    def cancel(self, key):
        with self.lock:
            job = self.jobs.get(key)
            if job and job["end"] is None:
                job["cancel"].set()
                job["state"] = "Cancelando"
                if job["start"] is None:
                    job.update(state="Cancelado", end=time.monotonic())

    def snapshot(self):
        with self.lock:
            now = time.monotonic()
            return {k: (j["state"], j["detail"], int((j["end"] or now) - (j["start"] or j["end"] or now)))
                    for k,j in self.jobs.items()}

    def _work(self):
        while True:
            job, callback = self.pending.get()
            try: self._run(job, callback)
            finally:
                self.pending.task_done()
                del callback

    def _run(self, job, callback):
        with self.lock:
            if job["end"] is not None: return
            job.update(start=time.monotonic(), state="Baixando")
        def notify(msg, fraction):
            with self.lock:
                job["detail"] = msg if fraction is None else f"{fraction:.0%} · {msg}"
        try:
            with monitor(job["cancel"], notify):
                report("Verificando cache")
                result = callback()
                report()
            state, detail = "Disponível", result
        except InterruptedError:
            state, detail = "Cancelado", "Selecione novamente para retomar."
        except Exception as exc:
            state, detail = "Falha", str(exc).split("?")[0][:180]
        with self.lock:
            job.update(state=state, detail=detail, end=time.monotonic())


DOWNLOADS = DownloadQueue()