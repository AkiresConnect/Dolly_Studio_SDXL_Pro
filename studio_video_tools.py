"""Ferramentas avançadas de vídeo — Export FFmpeg, Benchmark, Upscale, Interpolação, Keyframe."""
import csv
import secrets
import subprocess
import time
import threading
from pathlib import Path
from typing import List, Optional, Tuple
import gradio as gr
import imageio_ffmpeg
import imageio.v2 as io
import numpy as np

from studio_video_pipelines import OUT, history, generate, Cancelled, interrupt
from studio_video_presets import profiles, basic, ALL_PROFILES, ALL_CAMERAS
from studio_video_core import MODELS, WAN, LTX, get_video_model_choices, VIDEO_ENGINE
from studio_core import start_job, stop_job, finish_job, ui_log


# ============================================================
| EXPORT FFMPEG (UPSCALE + INTERPOLAÇÃO)
# ============================================================

def encode_copy(
    path: str,
    scale: int,
    fps: str,
    interpolation_mode: str = "mci",
) -> str:
    """Re-encode vídeo com upscale Lanczos e interpolação de movimento."""
    if not path:
        raise gr.Error("Escolha um vídeo.")
    
    filters = []
    
    # Interpolação de movimento (minterpolate)
    if fps != "Original":
        target_fps = int(fps)
        # Modos: mci (motion compensated), blend, random
        filters.append(
            f"minterpolate=fps={target_fps}:mi_mode={interpolation_mode}:mc_mode=aobmc:me_mode=bidir:vsbmc=1"
        )
    
    # Upscale Lanczos
    if int(scale) > 1:
        filters.append(f"scale=iw*{int(scale)}:ih*{int(scale)}:flags=lanczos:param0=3")
    
    if not filters:
        raise gr.Error("Escolha uma ampliação ou interpolação.")
    
    out = OUT / f"export_{secrets.token_hex(5)}.mp4"
    
    args = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin", "-loglevel", "error",
        "-i", str(path),
        "-vf", ",".join(filters),
        "-pix_fmt", "yuv420p",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "17",
        "-movflags", "+faststart",
        str(out),
    ]
    
    ui_log(f"[FFmpeg] Iniciando: {' '.join(args[:3])} ... {out.name}")
    start = time.time()
    result = subprocess.run(args, capture_output=True, text=True, timeout=1800)
    elapsed = time.time() - start
    
    if result.returncode:
        ui_log(f"[FFmpeg] Erro: {result.stderr[-500:]}", "ERROR")
        raise gr.Error(result.stderr[-400:])
    
    ui_log(f"[FFmpeg] Concluído em {elapsed:.1f}s: {out.name}")
    return str(out)


def encode_copy_async(
    path: str, scale: int, fps: str, interpolation_mode: str,
    progress: gr.Progress
) -> str:
    """Versão assíncrona com progresso (simulado)."""
    progress(0.1, desc="Preparando FFmpeg...")
    # FFmpeg não dá progresso fácil sem pipe, usar versão síncrona
    return encode_copy(path, scale, fps, interpolation_mode)


# ============================================================
| BENCHMARK AUTOMATIZADO
# ============================================================

def measure(
    models: List[str],
    selected_profiles: List[str],
    prompt: str,
    seed: int,
    camera: str,
    negative_preset: str,
    request: gr.Request,
    progress: gr.Progress,
) -> Tuple[str, str]:
    """Benchmark multi-modelo multi-perfil com CSV incremental."""
    if not models or not selected_profiles or not prompt.strip():
        raise gr.Error("Escolha motores, perfis e uma cena.")
    
    group = secrets.token_hex(5)
    csv_path = OUT / f"benchmark_{group}.csv"
    
    event = start_job(request.session_hash)
    cases = [(m, p) for m in models for p in selected_profiles]
    
    fields = [
        "motor", "perfil", "resultado", "largura", "altura", "quadros", "fps",
        "passos", "seed", "preparo_s", "geracao_s", "vram_GiB", "ram_GiB",
        "arquivo", "camera", "negativo", "avaliacao_manual"
    ]
    
    seed = int(seed) if seed is not None and seed >= 0 else secrets.randbits(32)
    neg = ALL_NEGATIVES.get(negative_preset, basic)
    
    try:
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            
            for i, (name, profile) in enumerate(cases):
                if event.is_set():
                    break
                
                def notify(frac, desc):
                    progress((i + frac) / len(cases), desc=f"{name} · {profile} · {desc}")
                
                spec_obj = get_model_spec(name)
                if not spec_obj:
                    writer.writerow(dict(
                        motor=name, perfil=profile, resultado="Modelo não encontrado"
                    ))
                    f.flush()
                    continue
                
                details = dict(
                    motor=name, comparacao="benchmark", segundos=(profiles[profile][2] - 1) // 24,
                    descricao=prompt, formato="Horizontal", loras=[], grupo=group,
                    variante=str(i + 1), origem="", referencia="", ajuste="",
                    camera=camera, quadro_final="", face_fix=False,
                    upscale_factor=1, interpolate_fps=24,
                )
                
                try:
                    generate(None, prompt, profile, "Horizontal", seed, 5, neg, "", 0,
                            details, notify, (), event, None)
                    writer.writerow(dict(history[-1], resultado="OK"))
                except Cancelled:
                    break
                except Exception as exc:
                    writer.writerow(dict(
                        motor=name, perfil=profile,
                        resultado=f"{type(exc).__name__}: {str(exc)[:180]}"
                    ))
                    f.flush()
                    yield f"Falha: {name} · {profile} · {exc}", str(csv_path)
                    return
                
                f.flush()
                yield f"{i+1}/{len(cases)} · {name} · {profile} ✓", str(csv_path)
        
        if event.is_set():
            yield "Interrompido pelo usuário.", str(csv_path)
        else:
            yield f"✅ Benchmark concluído! {len(cases)} testes. CSV: {csv_path.name}", str(csv_path)
    
    finally:
        finish_job(request.session_hash, event)


# ============================================================
| KEYFRAME EXTRACTION & PREVIEW
# ============================================================

def extract_keyframes(
    video_path: str,
    num_frames: int = 8,
    output_dir: Optional[str] = None,
) -> List[str]:
    """Extrai keyframes uniformemente distribuídos do vídeo."""
    if not video_path:
        raise gr.Error("Selecione um vídeo.")
    
    out_dir = Path(output_dir) if output_dir else OUT / f"keyframes_{secrets.token_hex(4)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    with io.get_reader(video_path) as reader:
        total = reader.count_frames()
        indices = [round(i * (total - 1) / (num_frames - 1)) for i in range(num_frames)]
        
        saved = []
        for idx, frame_idx in enumerate(indices):
            frame = Image.fromarray(reader.get_data(frame_idx)).convert("RGB")
            fname = out_dir / f"keyframe_{idx:02d}_f{frame_idx}.png"
            frame.save(fname, "PNG")
            saved.append(str(fname))
    
    return saved


def create_comparison_grid(
    video_paths: List[str],
    labels: Optional[List[str]] = None,
    fps: int = 24,
) -> str:
    """Cria grid de comparação lado a lado de múltiplos vídeos."""
    if len(video_paths) < 2:
        raise gr.Error("Envie pelo menos 2 vídeos.")
    
    readers = [io.get_reader(p) for p in video_paths]
    counts = [r.count_frames() for r in readers]
    min_frames = min(counts)
    
    out = OUT / f"compare_grid_{secrets.token_hex(5)}.mp4"
    
    # Usar primeiro vídeo como referência de tamanho
    first_frame = readers[0].get_data(0)
    h, w = first_frame.shape[:2]
    
    # Calcular grid
    cols = min(len(video_paths), 3)
    rows = (len(video_paths) + cols - 1) // cols
    grid_w = w * cols
    grid_h = h * rows
    
    writer = io.get_writer(str(out), fps=fps, quality=8, codec="libx264")
    
    try:
        for i in range(min_frames):
            grid = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)
            for idx, reader in enumerate(readers):
                frame = reader.get_data(i)
                r, c = divmod(idx, cols)
                y1, y2 = r * h, (r + 1) * h
                x1, x2 = c * w, (c + 1) * w
                grid[y1:y2, x1:x2] = frame
            
            # Adicionar labels se fornecidos
            if labels:
                import cv2
                for idx, label in enumerate(labels):
                    if idx < len(video_paths):
                        r, c = divmod(idx, cols)
                        cv2.putText(grid, label, (c * w + 10, r * h + 30),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            writer.append_data(grid)
    finally:
        writer.close()
        for r in readers:
            r.close()
    
    return str(out)


# ============================================================
| VIDEO INFO & METADATA
# ============================================================

def get_video_info(video_path: str) -> dict:
    """Retorna metadados detalhados do vídeo."""
    if not video_path or not Path(video_path).exists():
        return {}
    
    stat = Path(video_path).stat()
    info = {
        "arquivo": Path(video_path).name,
        "tamanho_mb": round(stat.st_size / (1024 * 1024), 2),
        "modificado": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime)),
    }
    
    try:
        with io.get_reader(video_path) as reader:
            meta = reader.get_meta_data()
            info.update({
                "fps": meta.get("fps", 0),
                "frames": meta.get("nframes", 0),
                "duracao_s": round(meta.get("nframes", 0) / max(meta.get("fps", 1), 1), 2),
                "codec": meta.get("codec", ""),
                "largura": meta.get("size", (0, 0))[0],
                "altura": meta.get("size", (0, 0))[1],
            })
    except Exception:
        pass
    
    # Procurar JSON associado
    json_path = Path(video_path).with_suffix(".json")
    if json_path.exists():
        try:
            info["metadados_json"] = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    
    return info


# ============================================================
| GRADIO UI - TOOLS TAB
# ============================================================

def tools_tab(shared, result_video):
    """Aba de ferramentas integrada na Aba Vídeo."""
    with gr.Tab("🛠️ Ferramentas"):
        # Export FFmpeg
        with gr.Accordion("📤 Exportar Cópia Processada (FFmpeg)", open=True):
            gr.Markdown("""
            **Processamento em CPU via FFmpeg.** Pode levar minutos dependendo da duração.
            O arquivo original é preservado.
            """)
            with gr.Row():
                scale = gr.Radio([1, 2, 3, 4], value=2, label="Ampliação (Lanczos)")
                fps = gr.Radio(["Original", "30", "48", "60", "120"], value="Original", label="FPS de Saída")
                interp_mode = gr.Radio(
                    ["mci", "blend", "random"],
                    value="mci",
                    label="Modo Interpolação",
                    info="mci=motion compensated (melhor), blend=mistura, random=aleatório"
                )
            export_btn = gr.Button("⚙️ Processar e Exportar", variant="primary")
            export_out = gr.File(label="Vídeo Processado")
            export_btn.click(
                encode_copy,
                [result_video, scale, fps, interp_mode],
                export_out,
                concurrency_limit=1,
            )
        
        # Benchmark
        with gr.Accordion("📊 Benchmark Multi-Modelo", open=False):
            gr.Markdown("""
            Executa múltiplos modelos × perfis em sequência. Cada teste usa GPU completa.
            Resultados salvos em CSV com métricas de tempo, VRAM e qualidade.
            """)
            with gr.Row():
                bench_models = gr.CheckboxGroup(
                    choices=get_video_model_choices(),
                    value=["wan22_ti2v_5b"],
                    label="Modelos",
                )
                bench_profiles = gr.CheckboxGroup(
                    choices=list(ALL_PROFILES.keys()),
                    value=["Prévia · 1 s", "Teste · 5 s"],
                    label="Perfis",
                )
            with gr.Row():
                bench_prompt = gr.Textbox(
                    value="A cinematic shot of a sailboat crossing a mountain lake at sunrise, volumetric lighting, 8k",
                    label="Prompt de Teste",
                    lines=2,
                )
                bench_camera = gr.Dropdown(
                    choices=list(ALL_CAMERAS.keys()),
                    value="Livre",
                    label="Câmera",
                )
            with gr.Row():
                bench_seed = gr.Number(value=42, minimum=0, maximum=4294967295, precision=0, label="Seed")
                bench_neg = gr.Dropdown(
                    choices=list(ALL_NEGATIVES.keys()),
                    value="Detalhado",
                    label="Negativo",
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
        
        # Keyframes
        with gr.Accordion("🔑 Extrair Keyframes", open=False):
            with gr.Row():
                kf_video = gr.Video(label="Vídeo de Origem", interactive=True)
                kf_count = gr.Slider(4, 20, 8, step=1, label="Número de Frames")
            kf_btn = gr.Button("🔑 Extrair")
            kf_gallery = gr.Gallery(label="Keyframes", columns=4, height=200)
            kf_btn.click(extract_keyframes, [kf_video, kf_count], kf_gallery)
        
        # Comparison Grid
        with gr.Accordion("📐 Grid de Comparação", open=False):
            gr.Markdown("Compara 2-6 vídeos lado a lado no mesmo arquivo.")
            cmp_videos = gr.Files(label="Vídeos para Comparar", file_types=[".mp4"], file_count="multiple")
            cmp_labels = gr.Textbox(label="Rótulos (opcional, separado por vírgula)", placeholder="Modelo A, Modelo B, Modelo C")
            cmp_btn = gr.Button("📐 Criar Grid")
            cmp_out = gr.Video(label="Grid de Comparação")
            cmp_btn.click(
                create_comparison_grid,
                [cmp_videos, cmp_labels],
                cmp_out,
            )
        
        # Video Info
        with gr.Accordion("ℹ️ Info do Vídeo", open=False):
            info_video = gr.Video(label="Vídeo", interactive=True)
            info_btn = gr.Button("📋 Obter Metadados")
            info_json = gr.JSON(label="Metadados")
            info_btn.click(get_video_info, info_video, info_json)


# ============================================================
| EXPORTS
# ============================================================

__all__ = [
    "tools_tab",
    "encode_copy",
    "measure",
    "extract_keyframes",
    "create_comparison_grid",
    "get_video_info",
]