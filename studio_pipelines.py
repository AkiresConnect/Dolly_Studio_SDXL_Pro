import math
import random
import time
import traceback
from typing import Generator, Tuple

import torch
from PIL import Image, ImageDraw, ImageFilter

from studio_core import (
    ANATOMY_NEGATIVE_BOOST,
    MODELS,
    RESOLUTIONS,
    STOP_EVENT,
    StudioEngine,
    auto_crop_reference_face,
    build_prompt_kwargs,
    composite_masked,
    create_zone_mask,
    detect_faces_boxes,
    extract_editor_image_and_mask,
    logger,
    prepare_sdxl_image,
    save_output_image,
    snap64,
)

ENGINE = StudioEngine()


def _resolve_model_id(model_key: str, custom_model: str) -> str:
    if custom_model and custom_model.strip():
        return custom_model.strip()
    return MODELS.get(model_key, MODELS["juggernaut_v9"])


def _merge_negative(negative_prompt: str, anatomy_boost: bool) -> str:
    neg = (negative_prompt or "").strip()
    if anatomy_boost:
        return f"{neg}, {ANATOMY_NEGATIVE_BOOST}" if neg else ANATOMY_NEGATIVE_BOOST
    return neg


def _safe_inpaint_steps(steps: int, strength: float) -> int:
    s = max(float(strength), 0.1)
    return max(int(steps), math.ceil(3 / s))


def refine_faces_in_image(
    img: Image.Image,
    prompt: str,
    negative_prompt: str,
    steps: int,
    cfg: float,
    seed: int,
    face_strength: float = 0.38,
) -> Tuple[Image.Image, int]:
    """ADetailer nativo: detecta rostos, recorta, re-renderiza em 768x768 e reintegra suavemente."""
    boxes = detect_faces_boxes(img)
    if not boxes:
        return img, 0

    inpaint_pipe = ENGINE.get_inpaint_pipe()
    result = img.convert("RGB").copy()
    iw, ih = result.size
    face_prompt = f"detailed realistic face, clear natural eyes, sharp focus, authentic skin texture, {prompt[:180]}"
    eff_steps = _safe_inpaint_steps(min(int(steps), 24), face_strength)

    for idx, (x, y, w, h) in enumerate(boxes):
        cx, cy = x + w // 2, y + h // 2
        side = int(max(w, h) * 1.9)
        half = side // 2
        x1 = max(0, cx - half)
        y1 = max(0, cy - half)
        x2 = min(iw, cx + half)
        y2 = min(ih, cy + half)
        cw, ch = x2 - x1, y2 - y1
        if cw < 48 or ch < 48:
            continue

        crop = result.crop((x1, y1, x2, y2)).resize((768, 768), Image.LANCZOS)

        mask = Image.new("L", (768, 768), 0)
        draw = ImageDraw.Draw(mask)
        draw.ellipse((96, 96, 672, 672), fill=255)
        mask_blur = mask.filter(ImageFilter.GaussianBlur(radius=36))

        p_kwargs = build_prompt_kwargs(inpaint_pipe, face_prompt, negative_prompt, cfg)
        gen = torch.Generator(device="cuda").manual_seed(int(seed) + 100 + idx)

        with torch.inference_mode():
            refined = inpaint_pipe(
                image=crop,
                mask_image=mask_blur,
                width=768,
                height=768,
                strength=float(face_strength),
                num_inference_steps=eff_steps,
                guidance_scale=float(cfg),
                generator=gen,
                **p_kwargs,
            ).images[0]

        blended = Image.composite(refined, crop, mask_blur).resize((cw, ch), Image.LANCZOS)
        result.paste(blended, (x1, y1))

    return result, len(boxes)


def run_txt2img(
    model_key,
    custom_model,
    accel_mode,
    sampler_key,
    prompt,
    negative_prompt,
    anatomy_boost,
    res_key,
    custom_w,
    custom_h,
    steps,
    cfg,
    num_images,
    seed,
    face_fix,
    face_strength,
    img_format,
    img_quality,
    use_offload,
) -> Generator:
    STOP_EVENT.clear()
    gallery_items = []
    batch_meta = []

    try:
        if not prompt or not prompt.strip():
            yield [], "Aviso: digite um prompt antes de gerar.", []
            return

        model_id = _resolve_model_id(model_key, custom_model)
        eff_sampler = "euler_trailing" if accel_mode in ("lightning_4", "lightning_8") else sampler_key
        eff_cfg = min(float(cfg), 2.5) if accel_mode in ("lightning_4", "lightning_8") else float(cfg)
        neg_final = _merge_negative(negative_prompt, bool(anatomy_boost))

        if res_key == "custom":
            width, height = snap64(custom_w), snap64(custom_h)
        else:
            width, height = RESOLUTIONS.get(res_key, (1024, 1024))

        yield [], f"Preparando modelo {model_id} (acelerador={accel_mode})...", []

        pipe = ENGINE.ensure_base_model(model_id, bool(use_offload))
        ENGINE.ensure_ip_adapter(None)
        ENGINE.ensure_lora(accel_mode, ENGINE.custom_lora_path, ENGINE.custom_lora_weight)
        ENGINE.apply_scheduler(eff_sampler)

        seed_val = int(seed) if seed is not None else -1
        base_seed = seed_val if seed_val >= 0 else random.randint(0, 2**31 - 1)
        total = int(num_images)
        p_kwargs = build_prompt_kwargs(pipe, prompt, neg_final, eff_cfg)
        t_start = time.time()

        for i in range(total):
            if STOP_EVENT.is_set():
                yield gallery_items, f"Lote interrompido pelo usuário após {len(gallery_items)}/{total} imagens.", batch_meta
                return

            cur_seed = base_seed + i
            t_img = time.time()
            gen = torch.Generator(device="cuda").manual_seed(cur_seed)

            with torch.inference_mode():
                img = pipe(
                    width=width,
                    height=height,
                    num_inference_steps=int(steps),
                    guidance_scale=eff_cfg,
                    generator=gen,
                    **p_kwargs,
                ).images[0]

            faces_fixed = 0
            if face_fix:
                img, faces_fixed = refine_faces_in_image(
                    img, prompt, neg_final, int(steps), eff_cfg, cur_seed, float(face_strength)
                )

            meta = {
                "mode": "txt2img",
                "model": model_id,
                "accel": accel_mode,
                "sampler": eff_sampler,
                "prompt": prompt,
                "negative_prompt": neg_final,
                "width": width,
                "height": height,
                "steps": int(steps),
                "cfg": eff_cfg,
                "seed": cur_seed,
                "faces_fixed": faces_fixed,
            }
            path = save_output_image(
                img, ENGINE.output_dir, f"img_{int(time.time())}", cur_seed, img_format, int(img_quality), meta
            )
            caption = f"Seed: {cur_seed} | {time.time() - t_img:.1f}s" + (
                f" | Rostos: {faces_fixed}" if faces_fixed else ""
            )
            gallery_items.append((path, caption))
            batch_meta.append({"path": path, "seed": cur_seed})

            status = (
                f"Gerada {i + 1}/{total} ({time.time() - t_start:.1f}s total) | "
                f"Última seed: {cur_seed} | {width}x{height} | Salvo em: {ENGINE.output_dir}"
            )
            yield gallery_items, status, batch_meta

        logger.info("Txt2Img finalizado: %d imagens em %.1fs", len(gallery_items), time.time() - t_start)

    except torch.cuda.OutOfMemoryError:
        ENGINE.unload_all()
        yield gallery_items, "ERRO DE VRAM (OOM): Ative 'Economizar VRAM (CPU Offload)' e tente novamente.", batch_meta
    except Exception as exc:
        tb = traceback.format_exc()
        logger.error("Erro Txt2Img: %s\n%s", exc, tb)
        yield gallery_items, f"ERRO: {type(exc).__name__}: {exc}\n\n{tb[-900:]}", batch_meta
    finally:
        torch.cuda.empty_cache()


def run_edit_inpaint(
    editor_val,
    edit_mode,
    model_key,
    custom_model,
    accel_mode,
    sampler_key,
    prompt,
    negative_prompt,
    anatomy_boost,
    strength,
    mask_blur,
    steps,
    cfg,
    seed,
    face_fix,
    img_format,
    img_quality,
    use_offload,
):
    try:
        base_img, mask_img = extract_editor_image_and_mask(editor_val)
        if base_img is None:
            return [], "Suba uma imagem (ou envie uma da galeria) antes de editar."
        if not prompt or not prompt.strip():
            return [], "Digite o prompt descrevendo a edição desejada."
        if edit_mode == "inpaint" and mask_img is None:
            return [], "Modo Inpaint selecionado, mas nenhuma área foi pintada com o pincel. Pinte onde quer editar ou mude para Img2Img."

        model_id = _resolve_model_id(model_key, custom_model)
        eff_sampler = "euler_trailing" if accel_mode in ("lightning_4", "lightning_8") else sampler_key
        eff_cfg = min(float(cfg), 2.5) if accel_mode in ("lightning_4", "lightning_8") else float(cfg)
        neg_final = _merge_negative(negative_prompt, bool(anatomy_boost))

        ENGINE.ensure_base_model(model_id, bool(use_offload))
        ENGINE.ensure_ip_adapter(None)
        ENGINE.ensure_lora(accel_mode, ENGINE.custom_lora_path, ENGINE.custom_lora_weight)
        ENGINE.apply_scheduler(eff_sampler)

        base_prepared = prepare_sdxl_image(base_img, max_side=1024)
        w, h = base_prepared.size
        seed_val = int(seed) if seed is not None else -1
        cur_seed = seed_val if seed_val >= 0 else random.randint(0, 2**31 - 1)
        gen = torch.Generator(device="cuda").manual_seed(cur_seed)
        eff_steps = _safe_inpaint_steps(int(steps), float(strength))
        t0 = time.time()

        if edit_mode == "inpaint":
            sub_pipe = ENGINE.get_inpaint_pipe()
            mask_resized = mask_img.resize((w, h), Image.LANCZOS)
            mask_for_pipe = (
                mask_resized.filter(ImageFilter.GaussianBlur(radius=int(mask_blur)))
                if int(mask_blur) > 0
                else mask_resized
            )
            p_kwargs = build_prompt_kwargs(sub_pipe, prompt, neg_final, eff_cfg)
            with torch.inference_mode():
                out = sub_pipe(
                    image=base_prepared,
                    mask_image=mask_for_pipe,
                    width=w,
                    height=h,
                    strength=float(strength),
                    num_inference_steps=eff_steps,
                    guidance_scale=eff_cfg,
                    generator=gen,
                    **p_kwargs,
                ).images[0]
            out = composite_masked(base_prepared, out, mask_resized, blur_px=max(int(mask_blur) // 2, 4))
        else:
            sub_pipe = ENGINE.get_img2img_pipe()
            p_kwargs = build_prompt_kwargs(sub_pipe, prompt, neg_final, eff_cfg)
            with torch.inference_mode():
                out = sub_pipe(
                    image=base_prepared,
                    strength=float(strength),
                    num_inference_steps=eff_steps,
                    guidance_scale=eff_cfg,
                    generator=gen,
                    **p_kwargs,
                ).images[0]

        faces_fixed = 0
        if face_fix:
            out, faces_fixed = refine_faces_in_image(out, prompt, neg_final, int(steps), eff_cfg, cur_seed)

        meta = {
            "mode": edit_mode,
            "model": model_id,
            "prompt": prompt,
            "strength": float(strength),
            "seed": cur_seed,
            "size": [w, h],
        }
        path = save_output_image(
            out, ENGINE.output_dir, f"edit_{int(time.time())}", cur_seed, img_format, int(img_quality), meta
        )
        status = f"Edição ({edit_mode}) concluída em {time.time() - t0:.1f}s | Seed: {cur_seed} | {w}x{h}"
        if faces_fixed:
            status += f" | Rostos refinados: {faces_fixed}"
        return [(path, f"{edit_mode} | Seed: {cur_seed}")], status

    except Exception as exc:
        tb = traceback.format_exc()
        logger.error("Erro Edit/Inpaint: %s\n%s", exc, tb)
        return [], f"ERRO: {type(exc).__name__}: {exc}\n\n{tb[-900:]}"
    finally:
        torch.cuda.empty_cache()


def run_ip_adapter_generation(
    ref_mode,
    ref_image,
    auto_crop,
    ip_scale,
    target_editor,
    target_strength,
    model_key,
    custom_model,
    accel_mode,
    sampler_key,
    prompt,
    negative_prompt,
    anatomy_boost,
    res_key,
    steps,
    cfg,
    seed,
    img_format,
    img_quality,
    use_offload,
):
    try:
        if ref_image is None:
            return [], "Suba uma imagem de referência (rosto, pessoa, carro ou objeto)."
        if not prompt or not prompt.strip():
            return [], "Digite um prompt descrevendo a cena ou contexto desejado."

        model_id = _resolve_model_id(model_key, custom_model)
        eff_sampler = "euler_trailing" if accel_mode in ("lightning_4", "lightning_8") else sampler_key
        eff_cfg = min(float(cfg), 2.5) if accel_mode in ("lightning_4", "lightning_8") else float(cfg)
        neg_final = _merge_negative(negative_prompt, bool(anatomy_boost))

        pipe = ENGINE.ensure_base_model(model_id, bool(use_offload))
        ENGINE.ensure_lora(accel_mode, ENGINE.custom_lora_path, ENGINE.custom_lora_weight)
        ENGINE.apply_scheduler(eff_sampler)
        ENGINE.ensure_ip_adapter(ref_mode, float(ip_scale))

        ref_pil = ref_image.convert("RGB")
        if ref_mode == "face" and auto_crop:
            ref_pil = auto_crop_reference_face(ref_pil)

        seed_val = int(seed) if seed is not None else -1
        cur_seed = seed_val if seed_val >= 0 else random.randint(0, 2**31 - 1)
        gen = torch.Generator(device="cuda").manual_seed(cur_seed)
        t0 = time.time()

        target_bg, target_mask = extract_editor_image_and_mask(target_editor)

        if target_bg is not None and target_mask is not None:
            sub_pipe = ENGINE.get_inpaint_pipe()
            bg_prep = prepare_sdxl_image(target_bg, max_side=1024)
            w, h = bg_prep.size
            m_res = target_mask.resize((w, h), Image.LANCZOS)
            m_blur = m_res.filter(ImageFilter.GaussianBlur(radius=12))
            eff_steps = _safe_inpaint_steps(int(steps), float(target_strength))
            p_kwargs = build_prompt_kwargs(sub_pipe, prompt, neg_final, eff_cfg)
            with torch.inference_mode():
                out = sub_pipe(
                    image=bg_prep,
                    mask_image=m_blur,
                    ip_adapter_image=ref_pil,
                    width=w,
                    height=h,
                    strength=float(target_strength),
                    num_inference_steps=eff_steps,
                    guidance_scale=eff_cfg,
                    generator=gen,
                    **p_kwargs,
                ).images[0]
            out = composite_masked(bg_prep, out, m_res, blur_px=8)
            mode_label = f"Inpaint + IP-Adapter ({ref_mode})"
        elif target_bg is not None:
            sub_pipe = ENGINE.get_img2img_pipe()
            bg_prep = prepare_sdxl_image(target_bg, max_side=1024)
            w, h = bg_prep.size
            eff_steps = _safe_inpaint_steps(int(steps), float(target_strength))
            p_kwargs = build_prompt_kwargs(sub_pipe, prompt, neg_final, eff_cfg)
            with torch.inference_mode():
                out = sub_pipe(
                    image=bg_prep,
                    ip_adapter_image=ref_pil,
                    strength=float(target_strength),
                    num_inference_steps=eff_steps,
                    guidance_scale=eff_cfg,
                    generator=gen,
                    **p_kwargs,
                ).images[0]
            mode_label = f"Img2Img + IP-Adapter ({ref_mode})"
        else:
            w, h = RESOLUTIONS.get(res_key, (1024, 1024))
            p_kwargs = build_prompt_kwargs(pipe, prompt, neg_final, eff_cfg)
            with torch.inference_mode():
                out = pipe(
                    ip_adapter_image=ref_pil,
                    width=w,
                    height=h,
                    num_inference_steps=int(steps),
                    guidance_scale=eff_cfg,
                    generator=gen,
                    **p_kwargs,
                ).images[0]
            mode_label = f"Nova Cena + IP-Adapter ({ref_mode})"

        meta = {
            "mode": mode_label,
            "model": model_id,
            "ip_scale": float(ip_scale),
            "prompt": prompt,
            "seed": cur_seed,
        }
        path = save_output_image(
            out, ENGINE.output_dir, f"ref_{int(time.time())}", cur_seed, img_format, int(img_quality), meta
        )
        return [(path, f"{mode_label} | Seed: {cur_seed}")], (
            f"{mode_label} concluído em {time.time() - t0:.1f}s | Seed: {cur_seed} | Scale: {ip_scale}"
        )

    except Exception as exc:
        tb = traceback.format_exc()
        logger.error("Erro IP-Adapter: %s\n%s", exc, tb)
        return [], f"ERRO: {type(exc).__name__}: {exc}\n\n{tb[-900:]}"
    finally:
        torch.cuda.empty_cache()


def run_multi_subject_composer(
    scene_prompt,
    layout_mode,
    subject_a,
    subject_b,
    zone_strength,
    model_key,
    custom_model,
    accel_mode,
    sampler_key,
    negative_prompt,
    anatomy_boost,
    res_key,
    steps,
    cfg,
    seed,
    face_fix,
    img_format,
    img_quality,
    use_offload,
) -> Generator:
    """Composicao em 3 etapas: Base unificada -> Refino isolado Zona A -> Refino isolado Zona B."""
    results = []
    try:
        if not subject_a.strip() or not subject_b.strip():
            yield [], "Preencha as descrições do Sujeito A e do Sujeito B."
            return

        model_id = _resolve_model_id(model_key, custom_model)
        eff_sampler = "euler_trailing" if accel_mode in ("lightning_4", "lightning_8") else sampler_key
        eff_cfg = min(float(cfg), 2.5) if accel_mode in ("lightning_4", "lightning_8") else float(cfg)
        neg_final = _merge_negative(negative_prompt, bool(anatomy_boost))
        w, h = RESOLUTIONS.get(res_key, (1152, 896))

        seed_val = int(seed) if seed is not None else -1
        cur_seed = seed_val if seed_val >= 0 else random.randint(0, 2**31 - 1)
        t0 = time.time()

        yield [], "Etapa 1/3: Gerando layout base unificado (iluminação e perspectiva)..."

        pipe = ENGINE.ensure_base_model(model_id, bool(use_offload))
        ENGINE.ensure_ip_adapter(None)
        ENGINE.ensure_lora(accel_mode, ENGINE.custom_lora_path, ENGINE.custom_lora_weight)
        ENGINE.apply_scheduler(eff_sampler)

        pos_hint = {
            "left_right": f"On the left side: {subject_a.strip()}. On the right side: {subject_b.strip()}.",
            "center_bg": f"In the foreground center: {subject_a.strip()}. In the background: {subject_b.strip()}.",
            "top_bottom": f"In the upper part: {subject_a.strip()}. In the lower part: {subject_b.strip()}.",
        }[layout_mode]

        base_prompt = f"{scene_prompt.strip()}, {pos_hint}" if scene_prompt.strip() else pos_hint
        p_base = build_prompt_kwargs(pipe, base_prompt, neg_final, eff_cfg)
        gen = torch.Generator(device="cuda").manual_seed(cur_seed)

        with torch.inference_mode():
            base_img = pipe(
                width=w,
                height=h,
                num_inference_steps=int(steps),
                guidance_scale=eff_cfg,
                generator=gen,
                **p_base,
            ).images[0]

        results.append((base_img, "1. Base Unificada"))
        yield results, "Etapa 2/3: Refinando isoladamente o Sujeito A (sem vazamento do Sujeito B)..."

        inpaint_pipe = ENGINE.get_inpaint_pipe()
        eff_inpaint_steps = _safe_inpaint_steps(int(steps), float(zone_strength))

        mask_a = create_zone_mask(w, h, layout_mode, "A")
        prompt_a = f"{subject_a.strip()}, {scene_prompt.strip()}" if scene_prompt.strip() else subject_a.strip()
        p_a = build_prompt_kwargs(inpaint_pipe, prompt_a, neg_final, eff_cfg)
        with torch.inference_mode():
            img_a = inpaint_pipe(
                image=base_img,
                mask_image=mask_a,
                width=w,
                height=h,
                strength=float(zone_strength),
                num_inference_steps=eff_inpaint_steps,
                guidance_scale=eff_cfg,
                generator=torch.Generator(device="cuda").manual_seed(cur_seed + 11),
                **p_a,
            ).images[0]
        step_a_img = composite_masked(base_img, img_a, mask_a, blur_px=0)
        results.append((step_a_img, "2. Após Refino Zona A"))
        yield results, "Etapa 3/3: Refinando isoladamente o Sujeito B (sem vazamento do Sujeito A)..."

        mask_b = create_zone_mask(w, h, layout_mode, "B")
        prompt_b = f"{subject_b.strip()}, {scene_prompt.strip()}" if scene_prompt.strip() else subject_b.strip()
        p_b = build_prompt_kwargs(inpaint_pipe, prompt_b, neg_final, eff_cfg)
        with torch.inference_mode():
            img_b = inpaint_pipe(
                image=step_a_img,
                mask_image=mask_b,
                width=w,
                height=h,
                strength=float(zone_strength),
                num_inference_steps=eff_inpaint_steps,
                guidance_scale=eff_cfg,
                generator=torch.Generator(device="cuda").manual_seed(cur_seed + 22),
                **p_b,
            ).images[0]
        final_img = composite_masked(step_a_img, img_b, mask_b, blur_px=0)

        faces_fixed = 0
        if face_fix:
            final_img, faces_fixed = refine_faces_in_image(
                final_img, f"{subject_a}, {subject_b}", neg_final, int(steps), eff_cfg, cur_seed
            )

        meta = {
            "mode": "multi_subject",
            "layout": layout_mode,
            "scene": scene_prompt,
            "subject_a": subject_a,
            "subject_b": subject_b,
            "seed": cur_seed,
        }
        path = save_output_image(
            final_img, ENGINE.output_dir, f"multi_{int(time.time())}", cur_seed, img_format, int(img_quality), meta
        )
        results.append((path, f"3. Final Multi-Sujeito (Seed: {cur_seed})"))
        status = f"Composição Multi-Sujeito concluída em {time.time() - t0:.1f}s | Seed: {cur_seed}"
        if faces_fixed:
            status += f" | Rostos refinados: {faces_fixed}"
        yield results, status

    except Exception as exc:
        tb = traceback.format_exc()
        logger.error("Erro Multi-Sujeito: %s\n%s", exc, tb)
        yield results, f"ERRO: {type(exc).__name__}: {exc}\n\n{tb[-900:]}"
    finally:
        torch.cuda.empty_cache()
