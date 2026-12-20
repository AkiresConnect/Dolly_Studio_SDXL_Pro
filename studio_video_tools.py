"""Ferramentas avançadas de vídeo — Export FFmpeg (Upscale + Interpolação), Benchmark, Keyframes e Grid."""
import csv
import json
import secrets
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import gradio as gr
import imageio.v2 as io
import imageio_ffmpeg
import numpy as np
from PIL import Image

from studio_core import finish_job, start_job, ui_log
from studio_video_core import LTX, MODELS, VIDEO_ENGINE, WAN, get_video_model_choices
from studio_video_models import (
    get_model_spec,
    get_negative_prompt,
    get_profile_seconds,
    resolve_camera_key,
    resolve_model_key,
    resolve_profile_key,
)
from studio_video_pipelines import Cancelled, OUT, generate, history, interrupt
from studio_video_presets import (
    ALL_CAMERAS,
    ALL_NEGATIVES,
    ALL_PROFILES,
    basic,
    get_camera_choices,
    get_negative_choices,
    get_profile_choices,
    profiles,
)


# ============================================================
# EXPORT FFMPEG (UPSCALE + INTERPOLAÇÃO)
# ============================================================

def encode_copy(
    path: str,
    scale: int,
    fps: str,
    interpolation_mode: str = "mci",
) -> str:
    """Re-encode de vídeo em CPU com upscale Lanczos e/ou interpolação de movimento."""
    if not path:
        raise gr.Error("Escolha ou gere um vídeo antes de exportar.")

    filters = []
    if fps != "Original":
        target_fps = int(fps)
        if interpolation_mode == "blend":
            filters.append(f"minterpolate=fps={target_fps}:mi_mode=blend")
        elif interpolation_mode == "dup":
            filters.append(f"minterpolate=fps={target_fps}:mi_mode=dup")
        else:
            filters.append(
                f"minterpolate=fps={target_fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1"
            )

    if int(scale) > 1:
        s = int(scale)
        filters.append(f"scale=trunc(iw*{s}/2)*2:trunc(ih*{s}/2)*2:flags=lanczos:param0=3")

    if not filters:
        raise gr.Error("Escolha uma ampliação (>1x) ou um novo FPS.")

    out = OUT / f"export_{secrets.token_hex(5)}.mp4"
    args = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-nostdin",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-vf",
        ",".join(filters),
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-c:a",
        "aac",
        "-preset",
        "medium",
        "-crf",
        "17",
        "-movflags",
        "+faststart",
        str(out),
    ]

    ui_log(f"[FFmpeg] Processando {Path(path).name} -> {out.name}...")
    start = time.time()
    result = subprocess.run(args, capture_output=True, text=True, timeout=1800)
    elapsed = time.time() - start

    if result.returncode:
        ui_log(f"[FFmpeg] Erro: {result.stderr[-500:]}", "ERROR")
        raise gr.Error(result.stderr[-400:] or "Falha no FFmpeg.")

    ui_log(f"[FFmpeg] Concluído em {elapsed:.1f}s: {out.name}")
    return str(out)


# ============================================================
# BENCHMARK AUTOMATIZADO MULTI-MODELO
# ============================================================

def measure(
    models: List[str],
    selected_profiles: List[str],
    prompt: str,
    seed: int,
    camera: str = "free",
    negative_preset: str = "detailed",
    request: gr.Request = None,
    progress: gr.Progress = gr.Progress(),
):
    """Benchmark multi-modelo × multi-perfil com CSV incremental."""
    if not models or not selected_profiles or not (prompt or "").strip():
        raise gr.Error("Escolha ao menos um modelo, um perfil e preencha o prompt de teste.")

    group = secrets.token_hex(5)
    csv_path = OUT / f"benchmark_{group}.csv"
    session = getattr(request, "session_hash", None)
    event = start_job(session)
    cases = [(resolve_model_key(m), resolve_profile_key(p)) for m in models for p in selected_profiles]

    fields = [
        "motor",
        "perfil",
        "resultado",
        "largura",
        "altura",
        "quadros",
        "fps",
        "passos",
        "seed",
        "preparo_s",
        "geracao_s",
        "vram_GiB",
        "ram_GiB",
        "arquivo",
        "camera",
        "negativo",
        "avaliacao_manual",
    ]

    eff_seed = int(seed) if seed is not None and seed >= 0 else secrets.randbits(32)
    neg = get_negative_prompt(negative_preset)
    cam_key = resolve_camera_key(camera)

    try:
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()

            for i, (name, prof_key) in enumerate(cases):
                if event.is_set():
                    break

                def notify(frac, desc):
                    if callable(progress):
                        progress((i + frac) / len(cases), desc=f"{name} · {prof_key} · {desc}")

                spec_obj = get_model_spec(name)
                if not spec_obj:
                    writer.writerow(dict(motor=name, perfil=prof_key, resultado="Modelo não encontrado"))
                    f.flush()
                    continue

                details = dict(
                    motor=name,
                    comparacao="benchmark",
                    segundos=get_profile_seconds(prof_key),
                    descricao=prompt,
                    formato="Horizontal",
                    loras=[],
                    grupo=group,
                    variante=str(i + 1),
                    origem="",
                    referencia="",
                    ajuste="",
                    camera=cam_key,
                    quadro_final="",
                    face_fix=False,
                    upscale_factor=1,
                    interpolate_fps=spec_obj.default_fps,
                )

                try:
                    generate(
                        None,
                        prompt,
                        prof_key,
                        "Horizontal",
                        eff_seed,
                        5.0,
                        neg,
                        "Recorte central",
                        0,
                        details,
                        notify,
                        (),
                        event,
                        None,
                    )
                    writer.writerow(dict(history[-1], resultado="OK"))
                except Cancelled:
                    break
                except Exception as exc:
                    writer.writerow(
                        dict(
                            motor=name,
                            perfil=prof_key,
                            resultado=f"{type(exc).__name__}: {str(exc)[:180]}",
                        )
                    )
                    f.flush()
                    yield f"⚠ Falha em {name} ({prof_key}): {exc}", str(csv_path)
                    continue

                f.flush()
                yield f"{i + 1}/{len(cases)} · {spec_obj.display_name} · {prof_key} ✓", str(csv_path)

        if event.is_set():
            yield "⏹ Benchmark interrompido pelo usuário.", str(csv_path)
        else:
            yield f"✅ Benchmark concluído ({len(cases)} execução(ões)). CSV: `{csv_path.name}`", str(csv_path)
    finally:
        finish_job(session, event)


# ============================================================
# KEYFRAME EXTRACTION & COMPARISON GRID
# ============================================================

def extract_keyframes(
    video_path: str,
    num_frames: int = 8,
    output_dir: Optional[str] = None,
) -> List[str]:
    """Extrai keyframes uniformemente distribuídos ao longo do vídeo."""
    if not video_path:
        raise gr.Error("Selecione um vídeo.")

    out_dir = Path(output_dir) if output_dir else OUT / f"keyframes_{secrets.token_hex(4)}"
    out_dir.mkdir(parents=True, exist_ok=True)

    with io.get_reader(video_path) as reader:
        total = max(reader.count_frames(), 1)
        count = max(int(num_frames), 2)
        indices = [min(round(i * (total - 1) / (count - 1)), total - 1) for i in range(count)]

        saved: List[str] = []
        for idx, frame_idx in enumerate(indices):
            frame = Image.fromarray(reader.get_data(frame_idx)).convert("RGB")
            fname = out_dir / f"keyframe_{idx:02d}_f{frame_idx}.png"
            frame.save(fname, "PNG")
            saved.append(str(fname))

    return saved


def create_comparison_grid(
    video_paths: List[Any],
    labels: Optional[Union[str, List[str]]] = None,
    fps: int = 24,
) -> str:
    """Cria grid MP4 lado a lado normalizando resoluções entre 2 a 6 vídeos."""
    clean_paths = [p.name if hasattr(p, "name") else str(p) for p in (video_paths or []) if p]
    if len(clean_paths) < 2:
        raise gr.Error("Envie pelo menos 2 vídeos MP4 para comparar.")

    parsed_labels: List[str] = []
    if isinstance(labels, str) and labels.strip():
        parsed_labels = [s.strip() for s in labels.split(",") if s.strip()]
    elif isinstance(labels, list):
        parsed_labels = [str(s).strip() for s in labels if str(s).strip()]

    readers = [io.get_reader(p) for p in clean_paths]
    counts = [max(r.count_frames(), 1) for r in readers]
    min_frames = min(counts)

    out = OUT / f"compare_grid_{secrets.token_hex(5)}.mp4"
    first_frame = readers[0].get_data(0)
    h, w = first_frame.shape[:2]
    # Garantir dimensões pares para libx264 yuv420p
    w = (w // 2) * 2
    h = (h // 2) * 2

    cols = min(len(clean_paths), 3)
    rows = (len(clean_paths) + cols - 1) // cols
    grid_w = w * cols
    grid_h = h * rows

    import cv2

    writer = io.get_writer(str(out), fps=fps, quality=8, codec="libx264")
    try:
        for i in range(min_frames):
            grid = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)
            for idx, reader in enumerate(readers):
                frame = reader.get_data(i)
                if frame.shape[0] != h or frame.shape[1] != w:
                    frame = cv2.resize(frame[:, :, :3], (w, h), interpolation=cv2.INTER_LANCZOS4)
                else:
                    frame = frame[:, :, :3]
                r, c = divmod(idx, cols)
                y1, y2 = r * h, (r + 1) * h
                x1, x2 = c * w, (c + 1) * w
                grid[y1:y2, x1:x2] = frame

                label = parsed_labels[idx] if idx < len(parsed_labels) else Path(clean_paths[idx]).stem
                if label:
                    cv2.putText(
                        grid,
                        label[:32],
                        (x1 + 12, y1 + 32),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75,
                        (0, 0, 0),
                        4,
                    )
                    cv2.putText(
                        grid,
                        label[:32],
                        (x1 + 12, y1 + 32),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75,
                        (255, 255, 255),
                        2,
                    )
            writer.append_data(grid)
    finally:
        writer.close()
        for r in readers:
            r.close()

    return str(out)


# ============================================================
# VIDEO INFO & METADATA
# ============================================================

def get_video_info(video_path: str) -> Dict[str, Any]:
    """Retorna metadados técnicos + JSON de geração associado do vídeo."""
    if not video_path or not Path(video_path).exists():
        return {}

    vpath = Path(video_path)
    stat = vpath.stat()
    info: Dict[str, Any] = {
        "arquivo": vpath.name,
        "tamanho_mb": round(stat.st_size / (1024 * 1024), 2),
        "modificado": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime)),
    }

    try:
        with io.get_reader(str(vpath)) as reader:
            meta = reader.get_meta_data()
            nframes = reader.count_frames()
            fps_val = meta.get("fps", 0) or 0
            info.update(
                {
                    "fps": fps_val,
                    "frames": nframes,
                    "duracao_s": round(nframes / max(fps_val, 1), 2),
                    "codec": meta.get("codec", ""),
                    "largura": meta.get("size", (0, 0))[0],
                    "altura": meta.get("size", (0, 0))[1],
                }
            )
    except Exception:
        pass

    json_path = vpath.with_suffix(".json")
    if json_path.exists():
        try:
            info["metadados_json"] = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    return info


# ============================================================
# GRADIO UI — TOOLS TAB
# ============================================================

def tools_tab(shared: Dict[str, Any], result_video):
    """Sub-aba de ferramentas integrada na Aba Vídeo."""
    with gr.Tab("🛠️ Ferramentas"):
        with gr.Accordion("📤 Exportar Cópia Processada (FFmpeg CPU)", open=True):
            gr.Markdown(
                "Processamento em CPU sobre o vídeo gerado atual (preserva o original). "
                "`mci` aplica compensação de movimento bidirecional; `blend` é muito mais rápido."
            )
            with gr.Row():
                scale = gr.Radio([1, 2, 3, 4], value=2, label="Ampliação (Lanczos)")
                fps = gr.Radio(["Original", "30", "48", "60", "120"], value="Original", label="FPS de Saída")
                interp_mode = gr.Radio(
                    ["mci", "blend", "dup"],
                    value="mci",
                    label="Modo de Interpolação",
                )
            export_btn = gr.Button("⚙️ Processar e Exportar", variant="primary")
            export_out = gr.File(label="Vídeo Processado (.MP4)")
            export_btn.click(
                encode_copy,
                [result_video, scale, fps, interp_mode],
                export_out,
                concurrency_limit=1,
            )

        with gr.Accordion("📊 Benchmark Multi-Modelo", open=False):
            gr.Markdown("Executa combinações de modelos × perfis em sequência na fila da GPU e gera relatório `.CSV`.")
            with gr.Row():
                bench_models = gr.CheckboxGroup(
                    choices=get_video_model_choices(),
                    value=["wan22_ti2v_5b"],
                    label="Modelos",
                )
                bench_profiles = gr.CheckboxGroup(
                    choices=get_profile_choices(),
                    value=["preview_1s", "standard_5s"],
                    label="Perfis",
                )
            with gr.Row():
                bench_prompt = gr.Textbox(
                    value="A cinematic shot of a sailboat crossing a mountain lake at sunrise, volumetric lighting, 8k",
                    label="Prompt de Teste",
                    lines=2,
                )
                bench_camera = gr.Dropdown(
                    choices=get_camera_choices(),
                    value="free",
                    label="Câmera",
                )
            with gr.Row():
                bench_seed = gr.Number(value=42, minimum=0, maximum=4294967295, precision=0, label="Seed fixa")
                bench_neg = gr.Dropdown(
                    choices=get_negative_choices(),
                    value="detailed",
                    label="Preset Negativo",
                )
            with gr.Row():
                bench_go = gr.Button("🚀 Iniciar Benchmark", variant="primary")
                bench_stop = gr.Button("⏹ Interromper", variant="stop")
            bench_status = gr.Markdown("")
            bench_csv = gr.File(label="CSV de Resultados")

            bench_go.click(
                measure,
                [bench_models, bench_profiles, bench_prompt, bench_seed, bench_camera, bench_neg],
                [bench_status, bench_csv],
                **shared,
            )
            bench_stop.click(interrupt, queue=False)

        with gr.Accordion("🔑 Extrair Keyframes", open=False):
            with gr.Row():
                kf_video = gr.Video(label="Vídeo de Origem", interactive=True)
                kf_count = gr.Slider(4, 20, value=8, step=1, label="Número de Frames")
            kf_btn = gr.Button("🔑 Extrair Keyframes")
            kf_gallery = gr.Gallery(label="Keyframes Extraídos", columns=4, height=220)
            kf_btn.click(extract_keyframes, [kf_video, kf_count], kf_gallery)

        with gr.Accordion("📐 Grid de Comparação", open=False):
            gr.Markdown("Combina 2 a 6 vídeos MP4 lado a lado no mesmo quadro.")
            cmp_videos = gr.Files(label="Vídeos para Comparar", file_types=[".mp4"], file_count="multiple")
            cmp_labels = gr.Textbox(
                label="Rótulos (opcional, separados por vírgula)",
                placeholder="Wan 2.2 5B, MiniMax H3, Wan 2.2 14B",
            )
            cmp_btn = gr.Button("📐 Criar Grid MP4")
            cmp_out = gr.Video(label="Grid de Comparação")
            cmp_btn.click(create_comparison_grid, [cmp_videos, cmp_labels], cmp_out)

        with gr.Accordion("ℹ️ Inspecionar Metadados do Vídeo", open=False):
            info_video = gr.Video(label="Vídeo", interactive=True)
            info_btn = gr.Button("📋 Obter Metadados")
            info_json = gr.JSON(label="Metadados")
            info_btn.click(get_video_info, info_video, info_json, queue=False)


__all__ = [
    "tools_tab",
    "encode_copy",
    "measure",
    "extract_keyframes",
    "create_comparison_grid",
    "get_video_info",
]
