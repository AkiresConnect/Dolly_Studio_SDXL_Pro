"""Planejamento de vídeo e interrupção cooperativa."""
from contextlib import contextmanager
import time
import torch
import psutil
from studio_download import report

GIB = 1024**3


def available_ram():
    # Colab pode informar mais RAM do host do que o limite do contêiner.
    from pathlib import Path
    available = psutil.virtual_memory().available
    for base, limit, current in (("/sys/fs/cgroup", "memory.max", "memory.current"),
                                 ("/sys/fs/cgroup/memory", "memory.limit_in_bytes", "memory.usage_in_bytes")):
        try:
            bound = int((Path(base) / limit).read_text())
            used = int((Path(base) / current).read_text())
            stats = dict(line.split() for line in (Path(base) / "memory.stat").read_text().splitlines())
            reclaimable = int(stats.get("inactive_file", 0))
            available = min(available, max(0, bound - used + reclaimable))
        except (ValueError, OSError):
            continue
    return available / GIB


def memory():
    ram = available_ram()
    if not torch.cuda.is_available():
        return 0., 0., ram
    free, total = torch.cuda.mem_get_info()
    reusable = max(0, torch.cuda.memory_reserved() - torch.cuda.memory_allocated())
    return min(total, free + reusable) / GIB, total / GIB, ram


def choose_plan(spec, width, height, frames, loaded=False, stats=None):
    free, total, ram = stats or memory()
    volume = width * height * frames / (832 * 480 * 121)
    # Margem para ativações e decodificação. Pesos em blocos quando necessário.
    extra = (7 if spec.is_modular else 4) * max(.25, volume) ** .75
    base = 12 if spec.is_modular else max(6, spec.vram_gb_min - 5)
    predicted = round((0 if loaded else base) + extra, 1)
    reduced = bool(total and (predicted + 3 > free or ram < (32 if spec.is_modular else 12)))
    summary = (f"VRAM livre e reutilizável {free:.1f}/{total:.1f} GiB · RAM disponível {ram:.1f} GiB"
               f" · necessidade adicional estimada ~{predicted:.1f} GiB")
    if reduced:
        summary += " · modo econômico recomendado"
    return reduced, summary


def check_memory(spec):
    free, total, ram = memory()
    if total and (ram < (12 if spec.is_modular else 4) or free < (8 if spec.is_modular else 4)):
        raise ValueError(f"Margem insuficiente para iniciar mesmo em blocos. VRAM livre {free:.1f} GiB, "
                         f"RAM disponível {ram:.1f} GiB. Libere memória ou selecione Wan 2.2 5B.")


@contextmanager
def watch_forward(pipe, event):
    """Interrompe também pipelines modulares sem callback de passo."""
    handles = []
    last = 0.
    def guard(*args):
        nonlocal last
        if event.is_set():
            raise InterruptedError("Cancelado pelo usuário.")
        now = time.monotonic()
        if now - last > .8:
            last = now
            if available_ram() < 2.5:
                raise MemoryError("RAM disponível abaixo da margem de segurança.")
    try:
        guard()
        for key in ("text_encoder", "transformer", "transformer_2", "vae", "audio_vae"):
            root = getattr(pipe, key, None)
            if not isinstance(root, torch.nn.Module):
                continue
            handles.append(root.register_forward_pre_hook(guard))
            for mod in root.modules():
                if isinstance(mod, torch.nn.ModuleList):
                    for child in mod:
                        handles.append(child.register_forward_pre_hook(guard))
        yield
    finally:
        for handle in handles:
            handle.remove()


def place_minimax(pipe, economical):
    # O H3 chama text_encoder.model diretamente. O offload por camada evita
    # transferir de uma vez o codificador inteiro ou o cabeçote de linguagem.
    from accelerate import cpu_offload
    from diffusers.hooks.group_offloading import apply_group_offloading
    device = torch.device("cuda")
    encoder = pipe.text_encoder
    if not hasattr(encoder, "model"):
        raise ValueError("Codificador MiniMax incompatível com a versão instalada.")
    report("Preparando codificador de texto por camada")
    cpu_offload(encoder, execution_device=device, offload_buffers=False)
    report("Preparando blocos do transformer")
    apply_group_offloading(pipe.transformer, onload_device=device,
                           offload_type="block_level", num_blocks_per_group=1 if economical else 3,
                           use_stream=False)
    for key in ("vae", "audio_vae"):
        report("Preparando " + key)
        module = getattr(pipe, key)
        if hasattr(module, "enable_tiling"):
            module.enable_tiling()
        module.to(device)
