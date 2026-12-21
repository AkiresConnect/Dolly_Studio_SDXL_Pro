"""Pipelines de geração de vídeo V5.4 — Foco em Wan 2.2 e MiniMax H3 (vídeo + áudio), Prompt Final editável e até 3 LoRAs com triggers."""
import csv
import hashlib
import inspect
import json
import os
from pathlib import Path
import secrets
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import zipfile

import gradio as gr
import imageio.v2 as io
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
import psutil
import torch

from studio_guard import choose_plan, watch_forward
from studio_download import monitor, report
from studio_core import (
    ANATOMY_NEGATIVE_BOOST,
    DRIVE_OUTPUT_DIR,
    ROOT_DIR,
    detect_faces_boxes,
    finish_job,
    start_job,
    stop_job,
    translate_batch_pt_en,
    translate_text_pt_en,
    ui_log,
)
from studio_video_core import (
    LTX,
    MINIMAX,
    MODELS,
    VIDEO_ENGINE,
    WAN,
    clean,
    release,
    resolve,
)
from studio_video_library import collect_video_lora_triggers, resolve_loras
from studio_video_models import (
    CAMERA_PRESETS,
    VIDEO_ENVIRONMENT_PRESETS,
    VIDEO_LIGHTING_PRESETS,
    VIDEO_MODELS,
    VIDEO_STYLE_PRESETS,
    VideoModelFamily,
    compose_camera_prompt,
    compose_video_final_prompt,
    get_model_spec,
    get_negative_prompt,
    get_profile_resolution_scale,
    get_profile_seconds,
    get_profile_steps,
    resolve_camera_key,
    resolve_model_key,
    resolve_profile_key,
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
# PROMPT ESTRUTURADO & PRÉVIA EDITÁVEL DO PROMPT FINAL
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

    positive_parts = [p for p in (lora_triggers, character, action, environment, tech_combined) if p and p.strip()]
    positive = ", ".join(positive_parts)
    return positive.strip(), video_negative.strip()


def estimate_video_prompt_tokens(pipe, prompt: str, negative: str) -> Dict[str, Any]:
    """Estima tokens para modelos de vídeo (UMT5 / Qwen3-VL / Gemma)."""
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


def build_video_preview_prompt(
    model_key: str,
    prompt: str,
    camera: str,
    neg: str,
    translate_pt: bool = False,
    l1: Optional[str] = None,
    w1: float = 0.75,
    t1: bool = True,
    l2: Optional[str] = None,
    w2: float = 0.75,
    t2: bool = True,
    l3: Optional[str] = None,
    w3: float = 0.75,
    t3: bool = True,
) -> Tuple[str, str, str]:
    """Monta a prévia editável do Prompt Final de Vídeo (Câmera + Triggers LoRA + Cena + Wildcards)."""
    raw_scene = expand_wildcards((prompt or "").strip(), WILDCARD_MANAGER)
    if translate_pt and raw_scene:
        raw_scene = translate_text_pt_en(raw_scene)
    triggers = collect_video_lora_triggers([(l1, w1, t1), (l2, w2, t2), (l3, w3, t3)])
    final_pos = compose_video_final_prompt(raw_scene, camera, triggers)
    final_neg = expand_wildcards((neg or "").strip(), WILDCARD_MANAGER)

    spec_obj = get_model_spec(model_key)
    active_pipe = VIDEO_ENGINE.pipe if (spec_obj and VIDEO_ENGINE.model_key == spec_obj.key) else None
    stats = estimate_video_prompt_tokens(active_pipe, final_pos, final_neg)
    neg_note = " · Negativo ignorado (CFG destilado)" if (spec_obj and spec_obj.guidance_distilled) else f" · Negativo ~{stats['neg']} tok"
    trig_note = f" · Triggers injetados: `{triggers}`" if triggers else ""
    info_md = f"**Tokens:** Positivo ~{stats['pos']}/{stats['max_tokens']}{neg_note}{trig_note}"
    return final_pos, final_neg, info_md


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
# KEYFRAME CONDITIONING (MiniMax H3 + LTX Video 2.0 + Wan 2.2)
# ============================================================

def prepare_keyframe_conditioning(
    first_frame: Optional[Image.Image],
    last_frame: Optional[Image.Image],
    num_frames: int,
    width: int,
    height: int,
    model_family: VideoModelFamily,
) -> Dict[str, Any]:
    """Prepara condicionamento de primeiro e/ou último quadro conforme a arquitetura."""
    extra: Dict[str, Any] = {}
    if model_family == VideoModelFamily.MINIMAX:
        if first_frame is not None:
            extra["image"] = first_frame.resize((width, height), Image.Resampling.LANCZOS)
        if last_frame is not None:
            extra["last_image"] = last_frame.resize((width, height), Image.Resampling.LANCZOS)
        return extra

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


# ============================================================
# SPEC RESOLUTION / FRAMES POR MODELO DE VÍDEO
# ============================================================

def spec(
    model_key: str,
    profile: str,
    layout: str,
    img: Optional[Image.Image],
    duration: int,
) -> Tuple[int, int, int, int, int]:
    """Resolve (largura, altura, num_frames, steps, fps) respeitando as restrições de Wan 2.2, MiniMax H3, LTX 2.0 e Hunyuan."""
    resolved_model = resolve_model_key(model_key)
    spec_obj = get_model_spec(resolved_model)
    if not spec_obj:
        raise ValueError(f"Modelo {model_key} não encontrado")

    prof_key = resolve_profile_key(profile)
    base_w, base_h = spec_obj.default_resolution
    base_fps = spec_obj.default_fps
    k = get_profile_steps(prof_key, spec_obj.family)
    scale = get_profile_resolution_scale(prof_key)

    if prof_key in ("hd_5s", "hd_10s"):
        w, h = spec_obj.hd_resolution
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

    if spec_obj.family == VideoModelFamily.MINIMAX:
        # MiniMax H3 usa num_frames = 17 * m + 5 entre 5s (124q) e ~10s (243q)
        raw_n = max(seconds * base_fps, spec_obj.min_frames)
        m = max(7, round((raw_n - 5) / 17))
        n = min(17 * m + 5, spec_obj.max_frames)
    else:
        n = min(seconds * base_fps + 1, spec_obj.max_frames)
        if spec_obj.family == VideoModelFamily.LTX and (n - 1) % 8 != 0:
            n = max(9, ((n - 1) // 8) * 8 + 1)
        elif spec_obj.family == VideoModelFamily.WAN and (n - 1) % 4 != 0:
            n = max(5, ((n - 1) // 4) * 4 + 1)

    return w, h, n, k, base_fps


def dimensions(profile: str, layout: str, img: Optional[Image.Image]) -> Tuple[int, int, int, int]:
    return spec(WAN, profile, layout, img, 0)[:4]


# ============================================================
# RECORD / EXPORT (COM SUPORTE A ÁUDIO NATIVO MINIMAX H3 / LTX 2.0)
# ============================================================

def record(
    frames: List[Image.Image],
    info: Dict[str, Any],
    audio: Any = None,
    audio_sample_rate: Optional[int] = None,
    event=None,
) -> Tuple[str, str, str]:
    from diffusers.utils import export_to_video

    stem = OUT / ("wan_" + secrets.token_hex(5))
    mp4_target = str(stem.with_suffix(".mp4"))
    before = time.perf_counter()

    exported_with_audio = False
    if audio is not None and audio_sample_rate:
        try:
            from diffusers.utils.export_utils import encode_video

            aud_tensor = torch.as_tensor(audio).detach().float().cpu()
            if aud_tensor.ndim == 3 and aud_tensor.shape[0] == 1:
                aud_tensor = aud_tensor[0]
            encode_video(
                frames,
                fps=info["fps"],
                output_path=mp4_target,
                audio=aud_tensor,
                audio_sample_rate=int(audio_sample_rate),
            )
            video = mp4_target
            exported_with_audio = True
            info["audio_sincronizado"] = True
        except Exception as exc:
            ui_log(f"[Export] Aviso ao muxar áudio nativo ({exc}); salvando vídeo MP4 padrão.", "WARNING")

    if not exported_with_audio:
        export_frames = frames * max(int(info.get("fps", 24)), 8) if len(frames) == 1 else frames
        if event is None:
            video = export_to_video(export_frames, mp4_target, fps=info["fps"], quality=8)
        else:
            with io.get_writer(mp4_target, fps=info["fps"], quality=8, codec="libx264", macro_block_size=1) as writer:
                for frame in export_frames:
                    if event.is_set():
                        raise Cancelled()
                    writer.append_data(np.asarray(frame.convert("RGB")))
            video = mp4_target
    if event is not None and event.is_set():
        raise Cancelled()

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

def _normalize_output_frames(raw_video: Any) -> List[Image.Image]:
    if isinstance(raw_video, (list, tuple)) and raw_video and isinstance(raw_video[0], (list, tuple)):
        raw_video = raw_video[0]
    elif isinstance(raw_video, np.ndarray) and raw_video.ndim == 5:
        raw_video = raw_video[0]
    elif torch.is_tensor(raw_video) and raw_video.ndim == 5:
        raw_video = raw_video[0]

    frames: List[Image.Image] = []
    for f in raw_video:
        if isinstance(f, Image.Image):
            frames.append(f.convert("RGB"))
        else:
            arr = f.detach().cpu().numpy() if torch.is_tensor(f) else np.asarray(f)
            if arr.dtype != np.uint8:
                if arr.max() <= 1.05:
                    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
                else:
                    arr = np.clip(arr, 0, 255).astype(np.uint8)
            frames.append(Image.fromarray(arr).convert("RGB"))
    return frames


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
    if last_frame and Path(last_frame).is_file():
        last_img = ImageOps.exif_transpose(Image.open(last_frame)).convert("RGB")

    model_key = resolve_model_key(details["motor"])
    spec_obj = get_model_spec(model_key)
    if not spec_obj:
        raise gr.Error(f"Modelo {model_key} não encontrado")

    prof_key = resolve_profile_key(profile)
    w, h, n, k, fps = spec(model_key, prof_key, layout, img, details["segundos"])
    k = int(steps or k)

    fitted_first: Optional[Image.Image] = fit(img, w, h, mode) if img is not None else None
    fitted_last: Optional[Image.Image] = fit(last_img, w, h, mode) if last_img is not None else None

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
        progress(0.01, desc="Preparando modelo de vídeo...")

        has_visual_cond = (fitted_first is not None) or (fitted_last is not None and spec_obj.is_modular)
        with monitor(stopped, lambda msg, frac: progress(.01, desc=msg)):
            report()
            variant_path = details.pop("_variant_path", "")
            model = VIDEO_ENGINE.load_model(model_key, has_visual_cond, variant_path) if variant_path else VIDEO_ENGINE.load_model(model_key, has_visual_cond)
        if stopped.is_set():
            raise Cancelled()

        if adapters or getattr(VIDEO_ENGINE, "adapters", ()):
            lora_list = [(p, wt, nm) for p, wt, nm in adapters]
            VIDEO_ENGINE.apply_multiple_loras(lora_list)

        sig = inspect.signature(model.__call__)
        params = sig.parameters
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

        def accepts(param_name: str) -> bool:
            return accepts_var_kw or (param_name in params)

        extra: Dict[str, Any] = {}
        if spec_obj.supports_last_frame and (fitted_first is not None or fitted_last is not None):
            kf_cond = prepare_keyframe_conditioning(fitted_first, fitted_last, n, w, h, spec_obj.family)
            for cond_k, cond_v in kf_cond.items():
                if accepts(cond_k):
                    extra[cond_k] = cond_v
            if not extra and fitted_first is not None and accepts("image"):
                extra["image"] = fitted_first
        elif fitted_first is not None and accepts("image"):
            extra["image"] = fitted_first

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ready = time.perf_counter()
        progress(0.05, desc="Codificando prompt e entrada...")

        def step_cb(pipe_ref, step_idx, timestep, callback_kwargs):
            if stopped.is_set():
                raise Cancelled()
            progress(
                0.05 + 0.88 * (step_idx + 1) / max(k, 1),
                desc=f"Passo {step_idx + 1}/{k}" if step_idx + 1 < k else "Decodificando vídeo...",
            )
            return callback_kwargs

        call_kwargs: Dict[str, Any] = {
            "prompt": prompt.strip(),
            "generator": torch.Generator(device="cpu").manual_seed(seed),
            **extra,
        }
        if accepts("height"):
            call_kwargs["height"] = h
        if accepts("width"):
            call_kwargs["width"] = w
        if accepts("num_inference_steps"):
            call_kwargs["num_inference_steps"] = k
        if n > 1 and accepts("num_frames"):
            call_kwargs["num_frames"] = n
        if accepts("frame_rate"):
            call_kwargs["frame_rate"] = float(fps)

        if not spec_obj.guidance_distilled:
            if accepts("guidance_scale"):
                call_kwargs["guidance_scale"] = float(cfg)
            if accepts("negative_prompt") and neg:
                call_kwargs["negative_prompt"] = neg

        if accepts("callback_on_step_end"):
            call_kwargs["callback_on_step_end"] = step_cb
        if spec_obj.is_modular and "output" in params:
            call_kwargs["output"] = ["videos", "audio", "sampling_rate"]
            call_kwargs["output_type"] = "pil"
            if hasattr(model, "blocks"):
                accepted = {param.name for param in model.blocks.inputs}
                call_kwargs = {k: v for k, v in call_kwargs.items() if k in accepted or k == "output"}
        elif accepts("output_type"):
            call_kwargs["output_type"] = "pil"

        hooks = []
        if spec_obj.is_modular and hasattr(model, "transformer"):
            completed = 0
            def after_step(module, args, output):
                nonlocal completed
                completed += 1
                if stopped.is_set():
                    raise Cancelled()
                progress(.06 + .81 * min(1, completed / k), desc=f"MiniMax H3 · passe {completed} de ~{k}")
            hooks.append(model.transformer.register_forward_hook(after_step))
            def decoding(*args):
                progress(.9, desc="Decodificando vídeo e áudio…")
            decoder = getattr(getattr(model, "vae", None), "decoder", None)
            if decoder is not None:
                hooks.append(decoder.register_forward_pre_hook(decoding))
        try:
            with torch.inference_mode(), watch_forward(model, stopped):
                out = model(**call_kwargs)
        finally:
            for hook in hooks:
                hook.remove()
        if stopped.is_set():
            raise Cancelled()

        audio_track = None
        audio_sr = None
        if isinstance(out, dict) and "videos" in out:
            frames = _normalize_output_frames(out["videos"])
            raw_aud = out.get("audio")
            audio_track = raw_aud[0] if isinstance(raw_aud, (list, tuple)) and raw_aud else raw_aud
            audio_sr = out.get("sampling_rate")
        elif hasattr(out, "frames") and out.frames is not None:
            frames = _normalize_output_frames(out.frames)
            if hasattr(out, "audio") and out.audio is not None:
                raw_aud = out.audio
                audio_track = raw_aud[0] if isinstance(raw_aud, (list, tuple)) and raw_aud else raw_aud
                voc = getattr(model, "vocoder", None)
                audio_sr = getattr(getattr(voc, "config", None), "output_sampling_rate", 24000)
        elif hasattr(out, "videos") and out.videos is not None:
            frames = _normalize_output_frames(out.videos)
            if hasattr(out, "audio") and out.audio is not None:
                raw_aud = out.audio
                audio_track = raw_aud[0] if isinstance(raw_aud, (list, tuple)) and raw_aud else raw_aud
                audio_sr = getattr(out, "sampling_rate", 24000)
        elif hasattr(out, "images") and out.images:
            frames = _normalize_output_frames(out.images[:1])
        else:
            raise RuntimeError("Formato de saída do pipeline de vídeo não reconhecido.")

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end = time.perf_counter()

        if stopped.is_set():
            raise Cancelled()

        face_fix = details.get("face_fix", False)
        face_strength = details.get("face_strength", 0.35)
        if face_fix:
            progress(0.92, desc="Refinando rostos...")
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

        progress(0.96, desc="Exportando MP4...")

        clean_details = {dk: dv for dk, dv in details.items() if not isinstance(dv, Image.Image)}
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
            cfg=0.0 if spec_obj.guidance_distilled else cfg,
            seed=seed,
            preparo_s=round(ready - start, 2),
            geracao_s=round(end - ready, 2),
            vram_GiB=round(torch.cuda.max_memory_allocated() / GB, 2) if torch.cuda.is_available() else 0,
            ram_GiB=round(peak[0], 2),
            prompt=prompt,
            negativo="" if spec_obj.guidance_distilled else neg,
            **clean_details,
        )

        if stopped.is_set():
            raise Cancelled()
        paths = record(frames, info, audio=audio_track, audio_sample_rate=audio_sr, event=stopped)
        dur_label = f"{len(frames) / fps:.2f}s ({len(frames)} quadros)"
        aud_badge = " · 🔊 Áudio Estéreo" if info.get("audio_sincronizado") else ""
        status = (
            f"**{w} × {h}** · {dur_label}{aud_badge} · Seed `{seed}`  \n"
            f"Preparo {ready - start:.1f}s · Geração {end - ready:.1f}s  \n"
            f"Picos de VRAM {info['vram_GiB']:.2f} GB · RAM {peak[0]:.2f} GB"
        )
        if audio_track is not None and not info.get("audio_sincronizado"):
            status += "  \nO áudio não pôde ser exportado. O MP4 ficou sem som."
        if details.get("faces_fixed", 0):
            status += f"  \nRostos refinados: {details['faces_fixed']}"

        return paths[0], status, paths[1], paths[2]

    except (Cancelled, InterruptedError):
        release()
        raise Cancelled() from None
    except (torch.cuda.OutOfMemoryError, MemoryError):
        release()
        raise
    except gr.Error:
        release()
        raise
    except Exception as exc:
        release()
        if stopped.is_set():
            raise Cancelled() from None
        if "out of memory" in str(exc).lower():
            raise MemoryError(str(exc)) from None
        raise gr.Error(f"Erro na geração de vídeo: {exc}") from exc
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
# VALIDAÇÃO E CHECK EM TEMPO REAL
# ============================================================

def validate(
    prompt: str,
    ab: str,
    neg: str,
    other: str,
    cfg: float,
    use_edited_final: bool = False,
    edited_pos: str = "",
) -> str:
    eff_text = (edited_pos if use_edited_final else prompt) or ""
    if not eff_text.strip():
        return "Preencha o Prompt Final editado." if use_edited_final else "Descreva a cena ou o movimento."
    if ab == "neg" and cfg <= 1:
        return "A/B de negativos exige CFG acima de 1."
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
    use_edited_final: bool = False,
    edited_pos: str = "",
    l1: Optional[str] = None,
    w1: float = 0.75,
    t1: bool = True,
    l2: Optional[str] = None,
    w2: float = 0.75,
    t2: bool = True,
    l3: Optional[str] = None,
    w3: float = 0.75,
    t3: bool = True,
) -> Tuple[str, Any, Any]:
    error = validate(prompt, ab, neg, other, cfg, use_edited_final, edited_pos)
    spec_obj = get_model_spec(model_key)
    if not spec_obj:
        return "Modelo inválido", gr.update(interactive=False), gr.update()

    if ab == "neg" and spec_obj.guidance_distilled:
        error = f"{spec_obj.display_name} possui CFG destilado (não usa prompt negativo). Use 'Sem / Com LoRA' ou 'Vídeo único'."

    prof_key = resolve_profile_key(profile)
    w, h, n, k, fps = spec(model_key, prof_key, "Automático", None, duration)
    secs_est = round((n - 1) / max(fps, 1), 1)
    secs_txt = f"~{secs_est:g}s ({n}q)"

    cost = ""
    if spec_obj.family == VideoModelFamily.WAN and "A100" in GPU and not duration and not steps:
        base_times = {"preview_1s": 8, "fast_2s": 29, "standard_5s": 88, "hd_5s": 303}
        if prof_key in base_times:
            cost = f" · ref A100 ≈ {round(base_times[prof_key] * (2 if ab != 'single' else 1))}s"

    if ab == "lora":
        cost += " · A sem LoRA / B com LoRA"
    if spec_obj.supports_native_audio:
        cost += " · 🔊 Vídeo+Áudio"

    if use_edited_final:
        final_upd = gr.update()
    else:
        triggers = collect_video_lora_triggers([(l1, w1, t1), (l2, w2, t2), (l3, w3, t3)])
        composed = compose_video_final_prompt(prompt or "", camera, triggers)
        final_upd = gr.update() if composed == (edited_pos or "") else gr.update(value=composed)

    return (
        error or f"**{w}×{h}** · {secs_txt} · **{int(steps or k)} passos** · {2 if ab != 'single' else 1} saída(s){cost}",
        gr.update(interactive=not error, value="🎬 Comparar A/B" if ab != "single" else "🎬 Gerar Vídeo"),
        final_upd,
    )


# ============================================================
# INTERRUPÇÃO E RENDER
# ============================================================

def interrupt(request: gr.Request = None):
    session = getattr(request, "session_hash", None)
    gr.Info("Parada solicitada. Aguardando o bloco atual." if stop_job(session) else "Nenhuma tarefa ativa nesta sessão.")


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
    l1: Optional[str] = None,
    w1: float = 0.75,
    l2: Optional[str] = None,
    w2: float = 0.75,
    l3: Optional[str] = None,
    w3: float = 0.75,
    t1: bool = True,
    t2: bool = True,
    t3: bool = True,
    use_edited_final: bool = False,
    edited_pos_prompt: str = "",
    edited_neg_prompt: str = "",
    face_fix: bool = False,
    request: gr.Request = None,
    progress: gr.Progress = gr.Progress(),
    automatic: bool = True,
    checkpoint=None,
):
    # Compatibilidade caso request/progress tenham sido passados posicionalmente no formato legado de 21 args
    if hasattr(l3, "session_hash") or callable(w3):
        request = l3
        progress = w3
        l3, w3 = None, 0.0

    error = validate(prompt, ab, neg, other, cfg, bool(use_edited_final), edited_pos_prompt or "")
    if error:
        gr.Warning(error)
        return

    resolved_key = resolve_model_key(model_key)
    spec_obj = get_model_spec(resolved_key)
    if not spec_obj:
        gr.Warning(f"Modelo '{model_key}' não encontrado.")
        return

    if ab == "neg" and spec_obj.guidance_distilled:
        gr.Warning(f"{spec_obj.display_name} não utiliza prompt negativo (CFG destilado).")
        return

    has_visual = bool(img_path) or (bool(last_frame) and spec_obj.is_modular)
    try:
        resolve(resolved_key, has_visual)
    except gr.Error as exc:
        gr.Warning(str(exc))
        return

    if last_frame and not spec_obj.supports_last_frame:
        raise gr.Error(f"Quadro final é suportado apenas por MiniMax H3 e LTX Video 2.0 (atual: {spec_obj.display_name}).")
    if last_frame and spec_obj.family == VideoModelFamily.LTX and not img_path:
        raise gr.Error("No LTX Video 2.0, envie também a foto inicial ao usar o quadro final.")

    session = getattr(request, "session_hash", None)
    event = start_job(session)
    try:
        width, height, count, _, _ = spec(resolved_key, profile, layout, None, duration)
        variant = (checkpoint or {}).get(resolved_key, "")
        loaded = VIDEO_ENGINE.pipe is not None and VIDEO_ENGINE.model_key == resolved_key and VIDEO_ENGINE.variant == variant
        low, summary = choose_plan(spec_obj, width, height, count, loaded)
        progress(.001, desc=summary)
        ui_log(summary)
        if not loaded:
            VIDEO_ENGINE.economical = bool(automatic and low)
        with monitor(event, lambda msg, frac: progress(.005, desc=msg)):
            report()
            raw_slots = [(l1, w1), (l2, w2), (l3, w3)]
            adapters = resolve_loras(resolved_key, has_visual, raw_slots)
            if ab == "lora" and not adapters:
                gr.Warning("Selecione pelo menos um LoRA com peso > 0 para comparação Sem/Com LoRA.")
                return
            if len(set(f for f, _, _ in adapters)) != len(adapters):
                gr.Warning("LoRA duplicado nos slots selecionados.")
                return
            if any(Path(f).suffix.lower() != ".safetensors" for f, _, _ in adapters):
                raise gr.Error("Use arquivos .safetensors.")
        
            lora_triggers = collect_video_lora_triggers([(l1, w1, bool(t1)), (l2, w2, bool(t2)), (l3, w3, bool(t3))])
        

        seed = int(seed) if seed is not None and seed >= 0 else secrets.randbits(32)
        reduced = bool(automatic and low)
        for attempt in range(2):
            if event.is_set():
                raise Cancelled()
            chosen = "preview_1s" if reduced else profile
            seconds = min(int(duration or get_profile_seconds(resolve_profile_key(profile))), 5 if spec_obj.is_modular else 1) if reduced else duration
            if reduced:
                gr.Warning("Proteção de memória ativa. Usando prévia reduzida com o mesmo modelo, seed e LoRAs.")
            try:
                yield from render(
                    resolved_key, last_frame, img_path, prompt, chosen, layout, seed, cfg, neg, mode,
                    camera, steps, ab, other, seconds, adapters, event, progress,
                    lora_triggers=lora_triggers, use_edited_final=bool(use_edited_final),
                    edited_pos_prompt=edited_pos_prompt or "", edited_neg_prompt=edited_neg_prompt or "",
                    face_fix=bool(face_fix), reduced=reduced, variant_path=variant,
                )
                return
            except (MemoryError, torch.cuda.OutOfMemoryError):
                if event.is_set():
                    raise Cancelled() from None
                if attempt or not automatic:
                    raise gr.Error("Memória insuficiente. Pesos mantidos em disco. Libere RAM e VRAM ou use Wan 2.2 5B em prévia.") from None
            # A exceção e os tensores locais precisam sair do escopo antes da coleta.
            release()
            clean()
            VIDEO_ENGINE.economical = True
            reduced = True
            progress(.01, desc="Memória insuficiente. Reiniciando uma vez em modo econômico.")
    except (Cancelled, InterruptedError):
        yield gr.skip(), "⏹ Interrompido. Vídeos concluídos ficam no histórico.", gr.skip(), gr.skip(), gr.skip()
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
    lora_triggers: str = "",
    use_edited_final: bool = False,
    edited_pos_prompt: str = "",
    edited_neg_prompt: str = "",
    face_fix: bool = False,
    reduced: bool = False,
    variant_path="",
):
    prof_key = resolve_profile_key(profile)
    cam_key = resolve_camera_key(camera)
    seconds = int(duration) if (duration and int(duration) > 0) else get_profile_seconds(prof_key)
    if not 1 <= seconds <= 15:
        raise gr.Error("Escolha entre 1 e 15 segundos.")

    if use_edited_final and edited_pos_prompt.strip():
        ui_log("[Vídeo] Usando Prompt Final editado manualmente pelo usuário.")
        full_prompt = expand_wildcards(edited_pos_prompt.strip(), WILDCARD_MANAGER)
        expanded_prompt = full_prompt
        base_neg = edited_neg_prompt.strip() if edited_neg_prompt.strip() else (neg or "")
        expanded_neg = expand_wildcards(base_neg, WILDCARD_MANAGER)
    else:
        expanded_prompt = expand_wildcards(prompt, WILDCARD_MANAGER)
        expanded_neg = expand_wildcards(neg or "", WILDCARD_MANAGER)
        full_prompt = compose_video_final_prompt(expanded_prompt, cam_key, lora_triggers)

    expanded_other = expand_wildcards(other or "", WILDCARD_MANAGER)
    seed = int(seed) if seed is not None and seed >= 0 else secrets.randbits(32)
    im = source(img_path)
    group = secrets.token_hex(5)
    files: List[str] = []
    comparison = ab
    ab_flag = comparison != "single"

    if comparison == "lora":
        expanded_other = expanded_neg

    from studio_library import LIBRARY

    labels = {row["sha"]: key for key, row in LIBRARY.video_loras.items() if row.get("sha")}
    table = str(OUT / "comparativo.csv")
    video = ""
    msg = ""
    meta = ""

    for variant, negative in ([("A", expanded_neg), ("B", expanded_other)] if ab_flag else [("A", expanded_neg)]):
        if event.is_set():
            raise Cancelled()

        selected = () if (comparison == "lora" and variant == "A") else adapters
        variant_prompt = (
            compose_camera_prompt(expanded_prompt, cam_key)
            if (comparison == "lora" and variant == "A" and not use_edited_final)
            else full_prompt
        )

        details = dict(
            arquivos_lora=[Path(f).stem for f, _, _ in selected],
            motor=model_key,
            quadro_final=Path(last_frame).name if last_frame else "",
            comparacao=comparison,
            segundos=seconds,
            descricao=expanded_prompt,
            prompt_final_editado=bool(use_edited_final),
            modo_economico=reduced,
            checkpoint=Path(variant_path).name if variant_path else "original",
            _variant_path=variant_path,
            formato=layout,
            loras=[(labels.get(Path(f).stem, nm or Path(f).name), wt) for f, wt, nm in selected],
            grupo=group,
            variante=variant,
            origem=Path(img_path).name if img_path else "",
            referencia=hashlib.sha256(im.tobytes()).hexdigest() if im else "",
            ajuste=mode if img_path else "",
            camera=cam_key,
            face_fix=bool(face_fix),
            face_strength=0.35,
            upscale_factor=1,
            interpolate_fps=24,
        )

        def update(frac, desc):
            progress((frac + (variant == "B")) / (2 if ab_flag else 1), desc=f"{variant} · {desc}")

        video, msg, meta, table = generate(
            im,
            variant_prompt,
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
        if reduced:
            msg = "Prévia reduzida por proteção de memória · " + msg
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
            if event.is_set():
                raise Cancelled()
            if f and Path(f).exists():
                z.write(f, Path(f).name)
    yield video, msg, meta, table, str(bundle)


# ============================================================
# HISTÓRICO E RESTORE
# ============================================================

def listing():
    items = [
        (
            f"{i + 1} · {r.get('motor', 'wan')} · {r.get('largura', '?')}×{r.get('altura', '?')} · "
            f"Seed {r.get('seed', '?')} · {str(r.get('descricao', r.get('prompt', '')))[:40]}",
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
        model_key = resolve_model_key(d.get("motor", WAN))
        if model_key not in VIDEO_MODELS:
            model_key = WAN

        prof_key = resolve_profile_key(d.get("perfil", "standard_5s"))
        cam_key = resolve_camera_key(d.get("camera", "free"))
        fmt = d.get("formato", "Automático")
        if fmt not in ("Automático", "Horizontal", "Vertical", "Quadrado"):
            fmt = "Automático"

        cfg_val = float(d.get("cfg", 5.0))
        steps_val = int(d.get("passos", 0))
        secs_val = int(d.get("segundos", max(1, round(int(d.get("quadros", 121)) / 24))))
        secs_val = min(max(secs_val, 0), 12)
        ajuste_val = d.get("ajuste") or "Preservar com bordas desfocadas"
        if ajuste_val not in ("Preservar com bordas desfocadas", "Recorte central"):
            ajuste_val = "Preservar com bordas desfocadas"

        # Restaura também o prompt manual e limpa o terceiro adaptador.
        values = [
            model_key,
            None,
            d.get("descricao", d.get("prompt", "")),
            prof_key,
            fmt,
            int(d.get("seed", 42)),
            cfg_val or 5.0,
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
            "none",
            bool(d.get("prompt_final_editado")),
            d.get("prompt", ""),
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
    "compose_video_final_prompt",
    "get_negative_prompt",
    "listing",
    "pick",
    "restore",
    "build_video_structured_prompt",
    "build_video_preview_prompt",
    "estimate_video_prompt_tokens",
    "refine_faces_in_video",
    "prepare_keyframe_conditioning",
    "post_process_video",
    "VIDEO_STYLE_PRESETS",
    "VIDEO_LIGHTING_PRESETS",
    "VIDEO_ENVIRONMENT_PRESETS",
    "history",
    "OUT",
    "Cancelled",
]
