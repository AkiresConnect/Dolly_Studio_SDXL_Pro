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
    previous = getattr(_ctx, "job", None)
    _ctx.job = cancel, notify
    try:
        yield
    finally:
        _ctx.job = previous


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
            for _ in range(10 * (1 + attempt)):
                report()
                time.sleep(.1)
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


def check_hub_access(repo, filename="model_index.json"):
    """Confere um arquivo protegido sem transferir pesos ou expor o token."""
    import re
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise ValueError("Identificador de repositório inválido.")
    report("Verificando acesso a " + repo)
    headers = _hf_headers()
    try:
        with requests.get(f"https://huggingface.co/{repo}/resolve/main/{filename}",
                          headers=headers, stream=True, timeout=(6, 12)) as response:
            status = response.status_code
    except requests.RequestException:
        raise ValueError("Falha de conexão com Hugging Face. Verifique a rede e tente novamente.") from None
    if status in (401, 403):
        reason = "Confirme a permissão do token e da conta" if headers else "Cadastre HF_TOKEN nos Secrets do Colab e autorize o notebook"
        raise ValueError(f"HTTP {status} · {reason}. Solicite ou aceite o acesso em https://huggingface.co/{repo}.")
    if status >= 400:
        raise ValueError(f"HTTP {status} · Confira o repositório e o arquivo {filename} em https://huggingface.co/{repo}.")
    report()
    return "Acesso confirmado · " + repo


def inspect_repo(repo, cache, exclude_prefixes=(), parts=False):
    folder = generic_repo_folder(repo, cache, subdir="video_hub_parts" if parts else "video_hub")
    with requests.Session() as session:
        return _prepare_generic_repo(repo, folder, session, exclude_prefixes, inspect_only=True)


def _prepare_generic_repo(repo, folder, session, exclude_prefixes=(), inspect_only=False):
    from concurrent.futures import as_completed

    marker = folder / ".ready.json"
    if repo_ready(folder):
        report("Modelo em cache · componentes locais")
        return str(folder)

    if inspect_only or repo == "MiniMaxAI/MiniMax-H3" or repo.startswith("Wan-AI/") or folder.parent.name.startswith("image_hub"):
        check_hub_access(repo)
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
    valid_exts = (".json", ".txt", ".model", ".tiktoken", ".jinja", ".vocab", ".yaml", ".yml", ".py", ".safetensors")

    all_names = {s["rfilename"] for s in siblings}
    plan = []
    manifest = {}
    for item in siblings:
        rfile = item["rfilename"]
        low = rfile.lower()
        if rfile.startswith(skip_Prefixes) or low.endswith(skip_exts) or rfile == ".gitattributes":
            continue
        if folder.parent.name.endswith("_parts") and low.startswith("transformer/") and (low.endswith(".safetensors") or low.endswith(".safetensors.index.json")):
            continue
        if not low.endswith(valid_exts):
            continue
        # O carregador local usa os nomes padrão, sem variant="fp16".
        if low.endswith(".fp16.safetensors") and rfile.replace(".fp16.", ".") in all_names:
            continue
        if Path(rfile).is_absolute() or ".." in Path(rfile).parts:
            raise ValueError("Caminho inválido no catálogo do modelo.")
        size = int(item.get("size") or 0)
        plan.append((rfile, size, (item.get("lfs") or {}).get("sha256")))
        manifest[rfile] = size

    if not plan:
        raise ValueError(f"{repo} · nenhum componente compatível encontrado.")

    rev = info.get("sha") or "main"

    folder.mkdir(parents=True, exist_ok=True)
    if repo == "MiniMaxAI/MiniMax-H3":
        required = ("text_encoder/", "vae/", "audio_vae/") + (() if folder.parent.name.endswith("_parts") else ("transformer/",))
        if not all(any(n.startswith(part) and n.endswith(".safetensors") for n in manifest) for part in required):
            raise ValueError("O repositório não contém todos os componentes do MiniMax H3.")
    # Reaproveita arquivos da carga automática da 5.2 quando a revisão e o tamanho coincidem.
    from huggingface_hub import try_to_load_from_cache
    missing = 0
    for name, size, _ in plan:
        report()
        dest = folder / name
        if dest.is_file() and dest.stat().st_size == size:
            continue
        for cache in (() if inspect_only else (str(folder.parent), None)):
            hit = try_to_load_from_cache(repo, name, revision=rev, cache_dir=cache)
            if isinstance(hit, str) and Path(hit).stat().st_size == size and not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(Path(hit).resolve(), dest)
                    break
                except OSError:
                    pass
        if not dest.is_file() or dest.stat().st_size != size:
            part = dest.with_name(dest.name + ".part")
            missing += max(0, size - (part.stat().st_size if part.exists() else 0))
    free = shutil.disk_usage(folder).free
    if inspect_only:
        notice = " · espaço insuficiente" if missing + 2**31 > free else ""
        return f"Até {missing/2**30:.1f} GiB para baixar · {free/2**30:.1f} GiB livres em disco{notice}"
    if missing + 2**31 > free:
        raise ValueError(f"Disco insuficiente. Faltam baixar {missing/2**30:.1f} GiB e há {free/2**30:.1f} GiB livres. Reserve mais 2 GiB.")
    report(f"{repo} · baixar {missing/2**30:.1f} GiB · disco livre {free/2**30:.1f} GiB")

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
    resp = session.get(f"https://huggingface.co/api/models/{repo}", params={"blobs":"true"}, headers=_hf_headers(), timeout=(10, 25))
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
        fetch(f"https://huggingface.co/{repo}/resolve/{info['sha']}/{src}", folder / dst, label, item["size"], (item.get("lfs") or {}).get("sha256"), headers=_hf_headers(), client=connection)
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

    def cancel_all(self):
        with self.lock:
            for key in self.jobs:
                self.cancel(key)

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