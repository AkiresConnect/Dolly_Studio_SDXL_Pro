"""Pipelines de geração de vídeo — multi-modelo, keyframe conditioning, A/B, face fix e pós-processamento."""
import csv
import hashlib
import inspect
import json
import os
import secrets
import subprocess
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple, Union

import gradio as gr
import imageio.v2 as io
import imageio_ffmpeg
import numpy as np
import psutil
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from studio_core import (
    ANATOMY_NEGATIVE_BOOST,
    DRIVE_OUTPUT_DIR,
    ENGINE,
    ROOT_DIR,
    detect_faces_boxes,
    finish_job,
    start_job,
    stop_job,
    translate_batch_pt_en,
    ui_log,
)
from studio_video_core import (
    ENABLE_8BIT_QUANTIZATION,
    ENABLE_FLASH_ATTN2,
    ENABLE_TORCH_COMPILE,
    LTX,
    MODELS,
    VIDEO_ENGINE,
    WAN,
    clean,
    release,
    resolve,
)
from studio_video_library import choices, resolve_loras
from studio_video_models import (
    CAMERA_PRESETS,
    NEGATIVE_PRESETS,
    QUALITY_PROFILES,
    VIDEO_ENVIRONMENT_PRESETS,
    VIDEO_LIGHTING_PRESETS,
    VIDEO_MODELS,
    VIDEO_STYLE_PRESETS,
    VideoModality,
    VideoModelFamily,
    compose_camera_prompt,
    get_model_spec,
    get_negative_prompt,
    get_profile_frames,
    get_profile_resolution_scale,
    get_profile_seconds,
    get_profile_steps,
    resolve_camera_key,
    resolve_model_key,
    resolve_profile_key,
    validate_lora_compatibility,
)
from studio_wildcards import WILDCARD_MANAGER, expand_wildcards

GPU = VIDEO_ENGINE.gpu_name
VRAM = VIDEO_ENGINE.vram_gb
dtype = VIDEO_ENGINE.dtype
RAM = psutil.virtual_memory().total / 2**30
GB = 2**30

OUT = Path(DRIVE_OUTPUT_DIR if os.getenv("DOLLY_VIDEO_DRIVE") == "1" else ROOT_DIR) / "dolly_videos"
OUT.mkdir(parents=True, exist_ok=True)

history: List[Dict[str, Any]] = []
for _meta_file in sorted(OUT.glob("wan_*.json"), key=lambda p: p.stat().st_mtime):
    try:
        _row = json.loads(_meta_file.read_text(encoding="utf8"))
        if _row.get("arquivo") == _meta_file.with_suffix(".mp4").name and _meta_file.with_suffix(".mp4").exists():
            history.append(_row)
    except (ValueError, TypeError, OSError, KeyError):
        continue


class Cancelled(Exception):
    pass


# ============================================================
# PROMPT ESTRUTURADO PARA VÍDEO
# ============================================================

def build_video_structured_prompt(
    character: str = "",
    action: str = "",
    environment: str = "",
    tech_details: str = "",
    style: str = "Livre (sem estilo extra)",
    lighting: str = "Livre",
    env_preset: str = "Livre",
    camera: str = "free",
    negative_base: str = "",
    anatomy_boost: bool = True,
    use_family_tags: bool = True,
    translate_pt_en: bool = True,
    lora_triggers: str = "",
) -> Tuple[str, str]:
    """Constrói prompt positivo e negativo estruturado para vídeo (com wildcards e tradução)."""
    parts = [
        expand_wildcards((character or "").strip()),
        expand_wildcards((action or "").strip()),
        expand_wildcards((environment or "").strip()),
        expand_wildcards((tech_details or "").strip()),
    ]
    if translate_pt_en:
        parts = translate_batch_pt_en(parts)
    character, action, environment, tech_details = parts

    style_str = VIDEO_STYLE_PRESETS.get(style, "")
    lighting_str = VIDEO_LIGHTING_PRESETS.get(lighting, "")
    env_str = VIDEO_ENVIRONMENT_PRESETS.get(env_preset, "")
    camera_str = CAMERA_PRESETS.get(resolve_camera_key(camera), "")

    tech_parts = [tech_details, style_str, lighting_str, env_str, camera_str]
    tech_combined = ", ".join([p for p in tech_parts if p])

    video_negative = get_negative_prompt("detailed", expand_wildcards((negative_base or "").strip()))
    if anatomy_boost:
        video_negative = f"{video_negative}, {ANATOMY_NEGATIVE_BOOST}"

    positive_parts = [p for p in (character, action, environment, tech_combined, lora_triggers) if p and p.strip()]
    positive = ", ".join(positive_parts)
    return positive.strip(), video_negative.strip()


def estimate_video_prompt_tokens(pipe, prompt: str, negative: str) -> Dict[str, Any]:
    """Estima tokens para modelos de vídeo (T5/Llama/CLIP)."""
    p = (prompt or "").strip()
    n = (negative or "").strip()
    estimated = True
    if pipe is not None and hasattr(pipe, "tokenizer") and pipe.tokenizer is not None:
        try:
            if callable(pipe.tokenizer):
                pos_tokens = len(pipe.tokenizer(p, add_special_tokens=False, truncation=False).input_ids)
                neg_tokens = len(pipe.tokenizer(n, add_special_tokens=False, truncation=False).input_ids)
                estimated = False
            else:
                pos_tokens = int(len(p.split()) * 1.3)
                neg_tokens = int(len(n.split()) * 1.3)
        except Exception:
            pos_tokens = int(len(p.split()) * 1.3)
            neg_tokens = int(len(n.split()) * 1.3)
    else:
        pos_tokens = int(len(p.split()) * 1.3)
        neg_tokens = int(len(n.split()) * 1.3)

    max_tokens = 512
    chunks = max(1, int(max(pos_tokens, neg_tokens) / 75) + 1)
    return {
        "estimated": estimated,
        "pos": int(pos_tokens),
        "neg": int(neg_tokens),
        "chunks": chunks,
        "max_tokens": max_tokens,
    }


# ============================================================
# FACE FIX & PÓS-PROCESSAMENTO PARA VÍDEO
# ============================================================

def refine_faces_in_video(
    frames: List[Image.Image],
    prompt: str,
    negative_prompt: str,
    steps: int,
    cfg: float,
    seed: int,
    face_strength: float = 0.35,
    cancel_event: Optional[threading.Event] = None,
    progress_callback: Optional[Callable] = None,
) -> Tuple[List[Image.Image], int]:
    """Aprimora nitidez e micro-contraste suave nas regiões de rosto detectadas frame a frame."""
    if not frames:
        return frames, 0

    import cv2

    total_faces = 0
    refined_frames: List[Image.Image] = []
    alpha = min(max(float(face_strength), 0.15), 0.65)

    for frame_idx, frame in enumerate(frames):
        if cancel_event and cancel_event.is_set():
            break

        boxes = detect_faces_boxes(frame)
        if not boxes:
            refined_frames.append(frame)
            continue

        refined_frame = frame.convert("RGB").copy()
        iw, ih = refined_frame.size

        for (x, y, w, h) in boxes:
            if cancel_event and cancel_event.is_set():
                break
            cx, cy = x + w // 2, y + h // 2
            side = int(max(w, h) * 1.8)
            half = side // 2
            x1, y1 = max(0, cx - half), max(0, cy - half)
            x2, y2 = min(iw, cx + half), min(ih, cy + half)
            cw, ch = x2 - x1, y2 - y1
            if cw < 40 or ch < 40:
                continue

            crop = refined_frame.crop((x1, y1, x2, y2))
            arr = np.array(crop)
            smooth = cv2.bilateralFilter(arr, d=5, sigmaColor=28, sigmaSpace=28)
            detail = cv2.addWeighted(arr, 1.35, smooth, -0.35, 0)
            enhanced = Image.fromarray(np.clip(detail, 0, 255).astype(np.uint8))

            mask = Image.new("L", (cw, ch), 0)
            pad_x, pad_y = cw // 7, ch // 7
            ImageDraw.Draw(mask).ellipse((pad_x, pad_y, cw - pad_x, ch - pad_y), fill=int(255 * alpha))
            mask = mask.filter(ImageFilter.GaussianBlur(radius=max(cw, ch) // 10))
            blended = Image.composite(enhanced, crop, mask)
            refined_frame.paste(blended, (x1, y1))
            total_faces += 1

        refined_frames.append(refined_frame)
        if progress_callback:
            progress_callback(frame_idx / len(frames), f"Refinando faces frame {frame_idx + 1}/{len(frames)}")

    return refined_frames, total_faces


def post_process_video(
    frames: List[Image.Image],
    upscale_factor: int,
    target_fps: int,
    source_fps: int,
    stop_event: threading.Event,
) -> List[Image.Image]:
    """Aplica upscale Lanczos nos frames caso solicitado durante o pipeline."""
    if not frames or upscale_factor <= 1:
        return frames
    out: List[Image.Image] = []
    for f in frames:
        if stop_event.is_set():
            break
        w, h = f.size
        out.append(f.resize((w * int(upscale_factor), h * int(upscale_factor)), Image.Resampling.LANCZOS))
    return out or frames


# ============================================================
# KEYFRAME CONDITIONING & IP-ADAPTER
# ============================================================

def prepare_keyframe_conditioning(
    first_frame: Optional[Image.Image],
    last_frame: Optional[Image.Image],
    num_frames: int,
    width: int,
    height: int,
    model_family: VideoModelFamily,
) -> Dict[str, Any]:
    """Prepara condicionamento de primeiro/último frame conforme a família do modelo."""
    extra: Dict[str, Any] = {}
    if model_family == VideoModelFamily.LTX:
        try:
            from diffusers.pipelines.ltx.pipeline_ltx_condition import LTXVideoCondition

            conditions = []
            if first_frame is not None:
                conditions.append(
                    LTXVideoCondition(image=first_frame.resize((width, height), Image.Resampling.LANCZOS), frame_index=0)
                )
            if last_frame is not None:
                conditions.append(
                    LTXVideoCondition(
                        image=last_frame.resize((width, height), Image.Resampling.LANCZOS),
                        frame_index=max(num_frames - 1, 0),
                    )
                )
            if conditions:
                extra["conditions"] = conditions
        except Exception:
            if first_frame is not None:
                extra["image"] = first_frame.resize((width, height), Image.Resampling.LANCZOS)
    elif first_frame is not None:
        extra["image"] = first_frame.resize((width, height), Image.Resampling.LANCZOS)
    return extra


def load_video_ip_adapter(
    pipe,
    model_family: VideoModelFamily,
    ip_adapter_type: str = "plus",
    scale: float = 0.6,
    reference_image: Optional[Image.Image] = None,
) -> bool:
    """Carrega IP-Adapter apenas se o pipeline ativo expuser suporte compatível."""
    if pipe is None or not hasattr(pipe, "load_ip_adapter"):
        ui_log(f"[IP-Adapter] Pipeline {model_family.value} não expõe load_ip_adapter.", "WARNING")
        return False
    if model_family != VideoModelFamily.FLUX:
        ui_log(
            f"[IP-Adapter] Pesos IP-Adapter SDXL não são compatíveis com o transformer 3D de {model_family.value}; ignorando.",
            "WARNING",
        )
        return False
    try:
        pipe.load_ip_adapter(
            "XLabs-AI/flux-ip-adapter",
            weight_name="ip_adapter.safetensors",
            image_encoder_pretrained_model_name_or_path="openai/clip-vit-large-patch14",
        )
        pipe.set_ip_adapter_scale(scale)
        return True
    except Exception as exc:
        ui_log(f"[IP-Adapter] Falha: {exc}", "WARNING")
        return False


# ============================================================
# SPEC RESOLUTION / FRAMES POR MODELO
# ============================================================

def spec(
    model_key: str,
    profile: str,
    layout: str,
    img: Optional[Image.Image],
    duration: int,
) -> Tuple[int, int, int, int, int]:
    """Resolve (largura, altura, num_frames, steps, fps) respeitando as restrições de cada arquitetura."""
    resolved_model = resolve_model_key(model_key)
    spec_obj = get_model_spec(resolved_model)
    if not spec_obj:
        raise ValueError(f"Modelo {model_key} não encontrado")

    prof_key = resolve_profile_key(profile)
    base_w, base_h = spec_obj.default_resolution
    base_fps = spec_obj.default_fps
    k = get_profile_steps(prof_key, spec_obj.family)

    # CogVideoX exige resolução fixa 720x480 e 49 frames @ 8fps
    if spec_obj.family == VideoModelFamily.COGVIDEO:
        return 720, 480, 49, k, 8

    # Modelos Keyframe de imagem (FLUX / Qwen Image / Z-Image)
    if spec_obj.max_frames <= 1 or "image-model" in spec_obj.tags:
        scale = get_profile_resolution_scale(prof_key)
        w = max(512, min(1536, (int(base_w * max(scale, 0.75)) // 64) * 64))
        h = max(512, min(1536, (int(base_h * max(scale, 0.75)) // 64) * 64))
        eff_layout = layout
        if eff_layout == "Automático" and img is not None:
            ratio = img.width / img.height
            eff_layout = "Quadrado" if 0.85 <= ratio <= 1.18 else ("Vertical" if ratio < 1 else "Horizontal")
        if eff_layout == "Horizontal" and w == h:
            w, h = 1152, 896
        elif eff_layout == "Vertical":
            w, h = (896, 1152) if w == h else (min(w, h), max(w, h))
        elif eff_layout == "Quadrado":
            w = h = max(512, (int((w * h) ** 0.5) // 64) * 64)
        return w, h, 1, k, base_fps

    # Modelos de Vídeo (Wan, LTX, Hunyuan, Krea, MiniMax)
    scale = get_profile_resolution_scale(prof_key)
    if spec_obj.key == "wan22_ti2v_5b" and prof_key in ("hd_5s", "hd_10s"):
        w, h = 1280, 704
    else:
        w = max(256, (int(round(base_w * scale)) // 32) * 32)
        h = max(256, (int(round(base_h * scale)) // 32) * 32)

    eff_layout = layout
    if eff_layout == "Automático" and img is not None:
        ratio = img.width / img.height
        eff_layout = "Quadrado" if 0.85 <= ratio <= 1.18 else ("Vertical" if ratio < 1 else "Horizontal")
    if eff_layout == "Vertical":
        w, h = min(w, h), max(w, h)
    elif eff_layout == "Horizontal":
        w, h = max(w, h), min(w, h)
    elif eff_layout == "Quadrado":
        w = h = max(256, (int((w * h) ** 0.5) // 32) * 32)

    seconds = int(duration) if (duration and int(duration) > 0) else get_profile_seconds(prof_key)
    n = min(seconds * base_fps + 1, spec_obj.max_frames)
    # Garantir (n - 1) múltiplo de 8 para LTX e múltiplo de 4 para Wan
    if spec_obj.family == VideoModelFamily.LTX and (n - 1) % 8 != 0:
        n = max(9, ((n - 1) // 8) * 8 + 1)
    elif spec_obj.family == VideoModelFamily.WAN and (n - 1) % 4 != 0:
        n = max(5, ((n - 1) // 4) * 4 + 1)

    return w, h, n, k, base_fps


def dimensions(profile: str, layout: str, img: Optional[Image.Image]) -> Tuple[int, int, int, int]:
    return spec("wan22_ti2v_5b", profile, layout, img, 0)[:4]


# ============================================================
# RECORD / EXPORT
# ============================================================

def record(frames: List[Image.Image], info: Dict[str, Any]) -> Tuple[str, str, str]:
    from diffusers.utils import export_to_video

    stem = OUT / ("wan_" + secrets.token_hex(5))
    before = time.perf_counter()
    if len(frames) == 1:
        frames[0].save(stem.with_suffix(".png"), "PNG")
        export_frames = frames * max(int(info.get("fps", 24)), 8)
    else:
        export_frames = frames
    video = export_to_video(export_frames, str(stem.with_suffix(".mp4")), fps=info["fps"], quality=8)
    meta = stem.with_suffix(".json")
    info.update(
        exportacao_s=round(time.perf_counter() - before, 2),
        reservada_GiB=round(torch.cuda.max_memory_reserved() / GB, 2) if torch.cuda.is_available() else 0,
        arquivo=Path(video).name,
        data_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    meta.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf8")
    history.append(info.copy())
    table = OUT / "comparativo.csv"
    with table.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in history for k in row)))
        writer.writeheader()
        writer.writerows(history)
    return video, str(meta), str(table)


# ============================================================
# GENERATE PRINCIPAL
# ============================================================

def generate(
    img: Optional[Image.Image],
    prompt: str,
    profile: str,
    layout: str,
    seed: Union[int, None],
    cfg: float,
    neg: str,
    mode: str,
    steps: int,
    details: Dict[str, Any],
    progress: Callable,
    adapters: Tuple,
    stopped: threading.Event,
    last_frame: Optional[str] = None,
) -> Tuple[str, str, str, str]:
    if not prompt or not prompt.strip():
        raise gr.Error("Descreva a cena ou o movimento.")

    seed = int(seed) if seed is not None and seed >= 0 else secrets.randbits(32)
    if img is not None:
        img = ImageOps.exif_transpose(img).convert("RGB")

    last_img = None
    if last_frame:
        last_img = Image.open(last_frame).convert("RGB")

    model_key = resolve_model_key(details["motor"])
    spec_obj = get_model_spec(model_key)
    if not spec_obj:
        raise gr.Error(f"Modelo {model_key} não encontrado")

    prof_key = resolve_profile_key(profile)
    w, h, n, k, fps = spec(model_key, prof_key, layout, img, details["segundos"])
    k = int(steps or k)

    fitted_first: Optional[Image.Image] = None
    if img is not None:
        fitted_first = fit(img, w, h, mode)

    start = time.perf_counter()
    stop_event = threading.Event()
    peak = [0.0]

    def sample_mem():
        proc = psutil.Process()
        while not stop_event.is_set():
            peak[0] = max(peak[0], proc.memory_info().rss / GB)
            stop_event.wait(0.2)

    mem_thread = threading.Thread(target=sample_mem, daemon=True)
    mem_thread.start()

    try:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        progress(0.01, desc="Preparando modelo...")

        model = VIDEO_ENGINE.load_model(model_key, img is not None)
        if stopped.is_set():
            raise Cancelled()

        # Aplicar ou descarregar LoRAs conforme variante atual
        if adapters or getattr(VIDEO_ENGINE, "adapters", ()):
            lora_list = [(p, wt, nm) for p, wt, nm in adapters]
            VIDEO_ENGINE.apply_multiple_loras(lora_list)

        # Preparar argumentos respeitando a assinatura real do pipeline carregado
        sig = inspect.signature(model.__call__)
        params = sig.parameters
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

        def accepts(param_name: str) -> bool:
            return accepts_var_kw or (param_name in params)

        extra: Dict[str, Any] = {}
        if spec_obj.family == VideoModelFamily.LTX and (fitted_first is not None or last_img is not None):
            kf_cond = prepare_keyframe_conditioning(fitted_first, last_img, n, w, h, spec_obj.family)
            if "conditions" in kf_cond and accepts("conditions"):
                extra["conditions"] = kf_cond["conditions"]
            elif fitted_first is not None and accepts("image"):
                extra["image"] = fitted_first
        elif fitted_first is not None and accepts("image"):
            extra["image"] = fitted_first

        ip_adapter_image = details.get("ip_adapter_image")
        ip_adapter_scale = details.get("ip_adapter_scale", 0.6)
        if ip_adapter_image and load_video_ip_adapter(
            model, spec_obj.family, "plus", ip_adapter_scale, ip_adapter_image
        ):
            if accepts("ip_adapter_image"):
                extra["ip_adapter_image"] = ip_adapter_image.resize((w, h), Image.Resampling.LANCZOS)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ready = time.perf_counter()
        progress(0.05, desc="Codificando entrada")

        def step_cb(pipe, step_idx, timestep, callback_kwargs):
            if stopped.is_set():
                raise Cancelled()
            progress(
                0.05 + 0.88 * (step_idx + 1) / max(k, 1),
                desc=f"Passo {step_idx + 1}/{k}" if step_idx + 1 < k else "Decodificando saída",
            )
            return callback_kwargs

        call_kwargs: Dict[str, Any] = {
            "prompt": prompt.strip(),
            "height": h,
            "width": w,
            "num_inference_steps": k,
            "guidance_scale": float(cfg),
            "generator": torch.Generator(device="cpu").manual_seed(seed),
            **extra,
        }
        if accepts("negative_prompt") and neg:
            call_kwargs["negative_prompt"] = neg
        if n > 1 and accepts("num_frames"):
            call_kwargs["num_frames"] = n
        if accepts("callback_on_step_end"):
            call_kwargs["callback_on_step_end"] = step_cb
        if accepts("output_type"):
            call_kwargs["output_type"] = "pil"

        with torch.inference_mode():
            out = model(**call_kwargs)

        if hasattr(out, "frames") and out.frames is not None:
            raw_frames = out.frames[0] if isinstance(out.frames, (list, tuple)) and isinstance(out.frames[0], (list, tuple)) else out.frames
            frames = [
                (f if isinstance(f, Image.Image) else Image.fromarray(np.asarray(f)).convert("RGB"))
                for f in raw_frames
            ]
        elif hasattr(out, "images") and out.images:
            frames = [
                (im_out if isinstance(im_out, Image.Image) else Image.fromarray(np.asarray(im_out)).convert("RGB"))
                for im_out in out.images[:1]
            ]
        else:
            raise RuntimeError("Formato de saída do pipeline não reconhecido.")

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end = time.perf_counter()

        if stopped.is_set():
            raise Cancelled()

        face_fix = details.get("face_fix", False)
        face_strength = details.get("face_strength", 0.35)
        if face_fix:
            progress(0.92, desc="Refinando faces...")
            frames, faces_fixed = refine_faces_in_video(
                frames, prompt, neg, k, cfg, seed, face_strength, stopped
            )
            details["faces_fixed"] = faces_fixed
        else:
            details["faces_fixed"] = 0

        upscale = details.get("upscale_factor", 1)
        interp_fps = details.get("interpolate_fps", fps)
        if upscale > 1 or interp_fps != fps:
            progress(0.94, desc="Pós-processamento...")
            frames = post_process_video(frames, upscale, interp_fps, fps, stopped)

        progress(0.96, desc="Exportando MP4")

        clean_details = {
            dk: dv
            for dk, dv in details.items()
            if not isinstance(dv, Image.Image)
        }
        info = dict(
            media_type="video",
            modelo=spec_obj.repo_id,
            gpu=GPU,
            precisao=str(dtype),
            modo="Imagem" if img is not None else "Texto",
            perfil=prof_key,
            largura=w,
            altura=h,
            quadros=len(frames),
            fps=fps,
            passos=k,
            cfg=cfg,
            seed=seed,
            preparo_s=round(ready - start, 2),
            geracao_s=round(end - ready, 2),
            vram_GiB=round(torch.cuda.max_memory_allocated() / GB, 2) if torch.cuda.is_available() else 0,
            ram_GiB=round(peak[0], 2),
            prompt=prompt,
            negativo=neg,
            **clean_details,
        )

        paths = record(frames, info)
        dur_label = "Keyframe (1 quadro)" if len(frames) == 1 else f"{len(frames) / fps:.2f}s ({len(frames)} quadros)"
        status = (
            f"**{w} × {h}** · {dur_label} · Seed `{seed}`  \n"
            f"Preparo {ready - start:.1f}s · Geração {end - ready:.1f}s  \n"
            f"VRAM {info['vram_GiB']:.2f} GB · RAM {peak[0]:.2f} GB"
        )
        if details.get("faces_fixed", 0):
            status += f"  \nRostos refinados: {details['faces_fixed']}"

        return paths[0], status, paths[1], paths[2]

    except Cancelled:
        release()
        raise
    except torch.cuda.OutOfMemoryError:
        release()
        raise gr.Error("VRAM insuficiente. Tente perfil menor, menor duração ou modelo mais leve.") from None
    except gr.Error:
        release()
        raise
    except Exception as exc:
        release()
        raise gr.Error(f"Erro na geração: {exc}") from exc
    finally:
        stop_event.set()
        mem_thread.join(timeout=1)
        clean()


# ============================================================
# UTILITÁRIOS DE IMAGEM
# ============================================================

def source(path: Optional[str]) -> Optional[Image.Image]:
    if path and Path(path).is_file():
        with Image.open(path) as im:
            return ImageOps.exif_transpose(im).convert("RGB")
    return None


def fit(im: Image.Image, w: int, h: int, mode: str) -> Image.Image:
    size = (w, h)
    bg = ImageOps.fit(im, size, method=Image.Resampling.LANCZOS)
    if mode == "Recorte central":
        return bg
    fg = ImageOps.contain(im, size, method=Image.Resampling.LANCZOS)
    bg = bg.filter(ImageFilter.GaussianBlur(16))
    bg.paste(fg, ((w - fg.width) // 2, (h - fg.height) // 2))
    return bg


def preview(
    path: Optional[str], profile: str, layout: str, mode: str, model_key: str
) -> Optional[Image.Image]:
    im = source(path)
    if im is not None:
        w, h, *_ = spec(model_key, profile, layout, im, 0)
        return fit(im, w, h, mode)
    return None


# ============================================================
# VALIDAÇÃO E CHECK
# ============================================================

def validate(prompt: str, ab: str, neg: str, other: str, cfg: float) -> str:
    if not (prompt or "").strip():
        return "Descreva a cena ou o movimento."
    if ab == "neg" and cfg <= 1:
        return "A/B exige CFG acima de 1. Ajuste a força do prompt."
    if ab == "neg" and " ".join((neg or "").split()) == " ".join((other or "").split()):
        return "Os negativos A e B são iguais. Altere B ou desative a comparação."
    return ""


def check(
    prompt: str,
    ab: str,
    neg: str,
    other: str,
    cfg: float,
    camera: str,
    profile: str,
    duration: int,
    steps: int,
    model_key: str,
) -> Tuple[str, Any, str]:
    error = validate(prompt, ab, neg, other, cfg)
    spec_obj = get_model_spec(model_key)
    if not spec_obj:
        return "Modelo inválido", gr.update(interactive=False), ""

    prof_key = resolve_profile_key(profile)
    w, h, n, k, fps = spec(model_key, prof_key, "Automático", None, duration)
    if spec_obj.max_frames <= 1:
        secs_txt = "Keyframe (1 quadro)"
    elif spec_obj.family == VideoModelFamily.COGVIDEO:
        secs_txt = "6.1s (49q @ 8fps)"
    else:
        secs_val = int(duration) if (duration and int(duration) > 0) else get_profile_seconds(prof_key)
        secs_txt = f"{secs_val}s ({n}q)"

    cost = ""
    if spec_obj.family == VideoModelFamily.WAN and "A100" in GPU and not duration and not steps:
        base_times = {"preview_1s": 8, "fast_2s": 29, "standard_5s": 88, "hd_5s": 303}
        if prof_key in base_times:
            cost = f" · ref A100 ≈ {round(base_times[prof_key] * (2 if ab != 'single' else 1))}s"

    if ab == "lora":
        cost += " · A sem LoRA / B com LoRA"

    final_prompt = compose_camera_prompt(prompt or "", camera)
    return (
        error or f"{w}×{h} · {secs_txt} · {int(steps or k)} passos · {2 if ab != 'single' else 1} saída(s){cost}",
        gr.update(interactive=not error, value="🎬 Comparar A/B" if ab != "single" else "🎬 Gerar Vídeo"),
        final_prompt,
    )


# ============================================================
# INTERRUPÇÃO E RENDER
# ============================================================

def interrupt(request: gr.Request = None):
    session = getattr(request, "session_hash", None)
    gr.Info("Parada solicitada." if stop_job(session) else "Nenhuma geração ativa.")


def run(
    model_key: str,
    last_frame: Optional[str],
    img_path: Optional[str],
    prompt: str,
    profile: str,
    layout: str,
    seed: int,
    cfg: float,
    neg: str,
    mode: str,
    camera: str,
    steps: int,
    ab: str,
    other: str,
    duration: int,
    l1: Optional[str],
    w1: float,
    l2: Optional[str],
    w2: float,
    request: gr.Request = None,
    progress: gr.Progress = gr.Progress(),
):
    error = validate(prompt, ab, neg, other, cfg)
    if error:
        gr.Warning(error)
        return

    resolved_key = resolve_model_key(model_key)
    try:
        resolve(resolved_key, bool(img_path))
    except gr.Error as exc:
        gr.Warning(str(exc))
        return

    spec_obj = get_model_spec(resolved_key)
    if last_frame and (not spec_obj or spec_obj.family != VideoModelFamily.LTX or not img_path):
        raise gr.Error("Quadro final só funciona com LTX Video + foto inicial.")

    adapters = resolve_loras(resolved_key, bool(img_path), [(l1, w1), (l2, w2)])
    if ab == "lora" and not adapters:
        gr.Warning("Selecione pelo menos um LoRA com peso > 0 para comparação Sem/Com LoRA.")
        return
    if len(set(f for f, _, _ in adapters)) != len(adapters):
        gr.Warning("LoRA duplicado nos slots 1 e 2.")
        return
    if any(Path(f).suffix.lower() != ".safetensors" for f, _, _ in adapters):
        raise gr.Error("Use arquivos .safetensors.")

    session = getattr(request, "session_hash", None)
    event = start_job(session)
    try:
        yield from render(
            resolved_key,
            last_frame,
            img_path,
            prompt,
            profile,
            layout,
            seed,
            cfg,
            neg,
            mode,
            camera,
            steps,
            ab,
            other,
            duration,
            adapters,
            event,
            progress,
        )
    except Cancelled:
        yield gr.skip(), "Interrompido. Vídeos concluídos ficam no histórico.", gr.skip(), gr.skip(), gr.skip()
    finally:
        finish_job(session, event)


def render(
    model_key: str,
    last_frame: Optional[str],
    img_path: Optional[str],
    prompt: str,
    profile: str,
    layout: str,
    seed: int,
    cfg: float,
    neg: str,
    mode: str,
    camera: str,
    steps: int,
    ab: str,
    other: str,
    duration: int,
    adapters: Tuple,
    event: threading.Event,
    progress: Callable,
):
    prof_key = resolve_profile_key(profile)
    cam_key = resolve_camera_key(camera)
    seconds = int(duration) if (duration and int(duration) > 0) else get_profile_seconds(prof_key)
    if not 1 <= seconds <= 10:
        raise gr.Error("Escolha entre 1 e 10 segundos.")

    expanded_prompt = expand_wildcards(prompt, WILDCARD_MANAGER)
    expanded_neg = expand_wildcards(neg or "", WILDCARD_MANAGER)
    expanded_other = expand_wildcards(other or "", WILDCARD_MANAGER)

    seed = int(seed) if seed is not None and seed >= 0 else secrets.randbits(32)
    im = source(img_path)
    group = secrets.token_hex(5)
    full_prompt = compose_camera_prompt(expanded_prompt, cam_key)
    files: List[str] = []
    comparison = ab
    ab_flag = comparison != "single"

    if comparison == "lora":
        expanded_other = expanded_neg

    from studio_library import LIBRARY

    labels = {row["sha"]: key for key, row in LIBRARY.video_loras.items()}
    table = str(OUT / "comparativo.csv")
    video = ""
    msg = ""
    meta = ""

    for variant, negative in ([("A", expanded_neg), ("B", expanded_other)] if ab_flag else [("A", expanded_neg)]):
        if event.is_set():
            raise Cancelled()

        selected = () if (comparison == "lora" and variant == "A") else adapters
        details = dict(
            arquivos_lora=[Path(f).stem for f, _, _ in selected],
            motor=model_key,
            quadro_final=Path(last_frame).name if last_frame else "",
            comparacao=comparison,
            segundos=seconds,
            descricao=expanded_prompt,
            formato=layout,
            loras=[(labels.get(Path(f).stem, nm or Path(f).name), wt) for f, wt, nm in selected],
            grupo=group,
            variante=variant,
            origem=Path(img_path).name if img_path else "",
            referencia=hashlib.sha256(im.tobytes()).hexdigest() if im else "",
            ajuste=mode if img_path else "",
            camera=cam_key,
            face_fix=False,
            face_strength=0.35,
            upscale_factor=1,
            interpolate_fps=24,
        )

        def update(frac, desc):
            progress((frac + (variant == "B")) / (2 if ab_flag else 1), desc=f"{variant} · {desc}")

        video, msg, meta, table = generate(
            im,
            full_prompt,
            prof_key,
            layout,
            seed,
            cfg,
            negative,
            mode,
            steps,
            details,
            update,
            selected,
            event,
            last_frame,
        )
        files.extend([video, meta])
        if variant == "A":
            yield video, msg, meta, table, None

    if ab_flag:
        video = str(OUT / f"AB_{group}.mp4")
        with io.get_reader(files[0]) as a, io.get_reader(files[2]) as b, io.get_writer(
            video, fps=history[-1]["fps"], quality=8, codec="libx264"
        ) as writer:
            for left, right in zip(a, b):
                if event.is_set():
                    raise Cancelled()
                writer.append_data(np.hstack((left, right)))
        files.append(video)
        msg = (
            f"**A à esquerda · B à direita** · Seed `{seed}` · "
            f"Geração {history[-2]['geracao_s']:.1f}s / {history[-1]['geracao_s']:.1f}s"
        )
        if comparison == "lora":
            msg = msg.replace("A à esquerda · B à direita", "A sem LoRA · B com LoRA")

    bundle = OUT / f"teste_{group}.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in files + ([table] if table and Path(table).exists() else []):
            if f and Path(f).exists():
                z.write(f, Path(f).name)
    yield video, msg, meta, table, str(bundle)


# ============================================================
# HISTÓRICO E RESTORE
# ============================================================

def listing():
    items = [
        (
            f"{i + 1} · {r.get('variante', 'A')} · {r.get('largura', '?')}×{r.get('altura', '?')} · "
            f"{r.get('seed', '?')} · {str(r.get('descricao', r.get('prompt', '')))[:42]}",
            r["arquivo"],
        )
        for i, r in enumerate(history)
        if "arquivo" in r
    ]
    return gr.update(choices=items[::-1], value=items[-1][1] if items else None)


def pick(name: str):
    if name and any(i.get("arquivo") == name for i in history):
        return str(OUT / name), str((OUT / name).with_suffix(".json"))
    return None, None


def restore(file: Any):
    if not file:
        raise gr.Error("Selecione uma configuração JSON.")
    fpath = file.name if hasattr(file, "name") else str(file)
    try:
        d = json.loads(Path(fpath).read_text(encoding="utf-8-sig"))
        model_key = resolve_model_key(d.get("motor", "wan22_ti2v_5b"))
        if model_key not in VIDEO_MODELS:
            raise ValueError(f"Modelo desconhecido: {model_key}")

        prof_key = resolve_profile_key(d.get("perfil", "standard_5s"))
        cam_key = resolve_camera_key(d.get("camera", "free"))
        fmt = d.get("formato", "Automático")
        if fmt not in ("Automático", "Horizontal", "Vertical", "Quadrado"):
            fmt = "Automático"

        cfg_val = float(d.get("cfg", 5.0))
        steps_val = int(d.get("passos", 0))
        secs_val = int(d.get("segundos", max(1, round(int(d.get("quadros", 121)) / 24))))
        secs_val = min(max(secs_val, 0), 10)
        ajuste_val = d.get("ajuste") or "Preservar com bordas desfocadas"
        if ajuste_val not in ("Preservar com bordas desfocadas", "Recorte central"):
            ajuste_val = "Preservar com bordas desfocadas"

        # Ordem exata dos 17 outputs conectados em studio_video_ui.py:
        # [model, last, prompt, profile, layout, seed, cfg, neg, camera, steps, duration, ab,
        #  img, lora_slots[0], lora_slots[2], mode, choose]
        values = [
            model_key,
            None,
            d.get("descricao", d.get("prompt", "")),
            prof_key,
            fmt,
            int(d.get("seed", 42)),
            cfg_val,
            d.get("negativo", ""),
            cam_key,
            steps_val,
            secs_val,
            "single",
            None,
            None,
            None,
            ajuste_val,
            gr.update(value=None),
        ]

        needs = [str(d.get("origem") or "imagem original")] if d.get("modo") == "Imagem" else []
        needs.extend(str(a[0]) if isinstance(a, (list, tuple)) else str(a) for a in d.get("loras", []))
        gr.Info("Configuração restaurada." + (" Reenvie: " + ", ".join(needs) if needs else ""))
        return values
    except Exception as exc:
        raise gr.Error(f"JSON incompatível: {exc}")


__all__ = [
    "generate",
    "run",
    "render",
    "interrupt",
    "check",
    "validate",
    "spec",
    "dimensions",
    "preview",
    "source",
    "fit",
    "compose_camera_prompt",
    "get_negative_prompt",
    "listing",
    "pick",
    "restore",
    "build_video_structured_prompt",
    "estimate_video_prompt_tokens",
    "refine_faces_in_video",
    "prepare_keyframe_conditioning",
    "load_video_ip_adapter",
    "post_process_video",
    "VIDEO_STYLE_PRESETS",
    "VIDEO_LIGHTING_PRESETS",
    "VIDEO_ENVIRONMENT_PRESETS",
    "history",
    "OUT",
    "Cancelled",
]
