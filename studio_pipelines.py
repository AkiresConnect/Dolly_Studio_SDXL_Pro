import math
from concurrent.futures import ThreadPoolExecutor, wait
from studio_download import monitor, report
import random
import time
import traceback
from typing import Generator, Optional, Tuple

import gradio as gr
import torch
from PIL import Image, ImageDraw, ImageFilter

from studio_core import (
    ANATOMY_NEGATIVE_BOOST,
    RESOLUTIONS,
    start_job,
    finish_job,
    StudioEngine,
    auto_crop_reference_face,
    build_prompt_kwargs,
    composite_masked,
    create_zone_mask,
    detect_faces_boxes,
    estimate_prompt_tokens,
    extract_editor_image_and_mask,
    get_recent_logs,
    prepare_sdxl_image,
    save_output_image,
    snap64,
    translate_batch_pt_en,
    translate_text_pt_en,
    ui_log,
)
from studio_library import LIBRARY
from studio_presets import compose_structured_prompt

ENGINE = StudioEngine()


def _safe_inpaint_steps(steps: int, strength: float) -> int:
    s = max(float(strength), 0.1)
    return max(int(steps), math.ceil(3 / s))


PROFILES = {
    "turbo_4": ("lightning_4", "euler_trailing", 4, 0.0, False),
    "fast_8": ("lightning_8", "euler_trailing", 8, 0.0, False),
    "preview": ("none", "dpmpp_2m_karras", 16, 5.0, False),
    "balanced": ("none", "dpmpp_2m_karras", 28, 5.5, False),
    "quality": ("none", "dpmpp_sde_karras", 38, 5.5, True),
}


def _resolve_profile_params(quality_profile, manual_accel, manual_sampler, manual_steps, manual_cfg, manual_face_fix):
    if quality_profile in PROFILES:
        return PROFILES[quality_profile]
    if quality_profile != "manual":
        raise ValueError("Perfil desconhecido. Selecione um perfil válido.")
    if manual_accel in ("lightning_4", "lightning_8"):
        return PROFILES["turbo_4" if manual_accel == "lightning_4" else "fast_8"]
    return "none", manual_sampler, int(manual_steps), float(manual_cfg), bool(manual_face_fix)


def profile_summary(*args):
    accel, sampler, steps, cfg, fix = _resolve_profile_params(*args)
    note = " · Negativo inativo com CFG ≤ 1" if cfg <= 1 else ""
    return (f"**{steps} passos** · CFG {cfg:g} · {sampler} · "
            f"{accel if accel != 'none' else 'SDXL'} · Face Fix {'sim' if fix else 'não'}{note}")


def translate_creation(blocks, mode):
    if mode == "pt":
        return translate_batch_pt_en(blocks[:3], force=True) + blocks[3:]
    if mode == "auto" or mode is True:
        return translate_batch_pt_en(blocks)
    return blocks


def token_summary(stats, cfg=None):
    limit = stats["max_tokens"]
    kind = "Estimativa" if stats["estimated"] else "Tokens"
    msg = f"**{kind}** · Positivo {stats['pos']}/{limit} · Negativo {stats['neg']}/{limit}"
    for key, label in (("pos", "positivo"), ("neg", "negativo")):
        if key == "neg" and cfg is not None and cfg <= 1:
            msg += " · Negativo inativo"
        elif stats[key] > limit:
            msg += f" · ⚠ Excesso no {label} de {stats[key]-limit} tokens"
    return msg


def resolve_mix(primary_id, values):
    primary = LIBRARY.get_lora(primary_id)
    if not primary:
        return []
    sources = {primary["source"]}
    selected = []
    for lid, weight, triggers in zip(values[::3], values[1::3], values[2::3], strict=True):
        item = LIBRARY.get_lora(lid)
        if not item:
            continue
        if item["source"] in sources:
            raise ValueError(f"LoRA repetido na combinação: {item['name']}. Escolha outro ou desative o repetido.")
        sources.add(item["source"])
        selected.append(dict(item, weight=round(float(weight), 3), use_triggers=bool(triggers)))
    return selected


def mix_triggers(primary, enabled, extras):
    tags = [primary["trigger_words"]] if primary and enabled else []
    tags.extend(item["trigger_words"] for item in extras if item["use_triggers"])
    return ", ".join(tag for tag in tags if tag)


def _prepare_model_and_lora(
    ckpt_id: str,
    lora_id: str,
    lora_weight: float,
    accel_mode: str,
    sampler_key: str,
    use_offload: bool,
    use_vae_fp16_fix: bool = False,
    keep_ip_adapter: bool = False,
    extras=(),
):
    ckpt = LIBRARY.get_checkpoint(ckpt_id)
    lora = LIBRARY.get_lora(lora_id)

    pipe = ENGINE.ensure_base_model(ckpt["source"], bool(use_offload), use_vae_fp16_fix=bool(use_vae_fp16_fix))
    if not keep_ip_adapter:
        ENGINE.ensure_ip_adapter(None)

    lora_info_msg = ENGINE.ensure_lora(
        accel_mode=accel_mode,
        custom_lora=lora["source"] if lora else None,
        custom_weight=float(lora_weight) if lora else 0.85,
        custom_label=lora["name"] if lora else "", extras=extras,
    )
    report("Configurando sampler e finalizando a carga")
    ENGINE.apply_scheduler(sampler_key)
    return pipe, ckpt, lora, lora_info_msg


def load_with_status(cancel, *args):
    """A fila continua ocupada até o fim da carga, mesmo se o navegador sair."""
    latest = ["Verificando modelo e cache", None]
    def notify(msg, fraction):
        latest[:] = [msg, fraction]
        if fraction is None or fraction == 1:
            ui_log(msg)

    def prepare():
        with monitor(cancel, notify):
            return _prepare_model_and_lora(*args)

    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as worker:
        task = worker.submit(prepare)
        try:
            while not task.done():
                elapsed = int(time.monotonic()-start)
                msg, fraction = latest
                if fraction is not None:
                    msg += f" · {fraction:.0%}"
                if cancel.is_set():
                    msg = "Cancelando após a operação em curso"
                yield f"{msg} · {elapsed}s"
                wait([task], timeout=.8)
            return task.result()
        finally:
            if not task.done():
                cancel.set()


def preload_creation(ckpt, lora, weight, profile, accel, sampler, steps, cfg, face, offload, vae,
                     lora_2="none", weight_2=.85, triggers_2=True, lora_3="none", weight_3=.85, triggers_3=True, lora_4="none", weight_4=.85, triggers_4=True,
                     request: gr.Request = None):
    session = getattr(request, "session_hash", None)
    cancel = start_job(session)
    try:
        accel, sampler, *_ = _resolve_profile_params(profile, accel, sampler, steps, cfg, face)
        extras = resolve_mix(lora, (lora_2, weight_2, triggers_2, lora_3, weight_3, triggers_3, lora_4, weight_4, triggers_4))
        label = LIBRARY.get_checkpoint(ckpt)["name"].split(" (")[0]
        for msg in load_with_status(cancel, ckpt, lora, weight, accel, sampler, offload, vae, False, extras):
            yield f"{label} · {msg}", get_recent_logs()
        yield "Carga cancelada." if cancel.is_set() else f"{label} pronto · {ENGINE.active_adapters_desc}", get_recent_logs()
    except Exception as exc:
        ui_log(f"Carga interrompida. {exc}", "ERROR")
        yield str(exc)[:300], get_recent_logs()
    finally:
        finish_job(session, cancel)


def _make_step_callback(
    progress: Optional[gr.Progress],
    img_idx: int,
    total_imgs: int,
    total_steps: int,
    step_start_ts: float,
    label: str = "Imagem",
    cancel_event=None,
):
    def _callback(pipe_ref, step_idx, timestep, callback_kwargs):
        cur_step = step_idx + 1
        elapsed = max(time.time() - step_start_ts, 0.01)
        sec_per_it = elapsed / cur_step
        rem_steps = max(total_steps - cur_step, 0)
        eta = rem_steps * sec_per_it
        frac = (img_idx + min(cur_step / max(total_steps, 1), 1.0)) / max(total_imgs, 1)
        if progress is not None:
            progress(
                min(max(frac, 0.02), 0.99),
                desc=f"{label} {img_idx + 1}/{total_imgs} — Passo {cur_step}/{total_steps} ({sec_per_it:.1f}s/it • ~{eta:.0f}s restantes)",
            )
        if cancel_event is not None and cancel_event.is_set():
            pipe_ref._interrupt = True
        return callback_kwargs

    return _callback


def build_preview_prompt(
    ckpt_id,
    lora_id,
    character_prompt,
    scene_action_prompt,
    environment_prompt,
    positive_tech_prompt,
    translate_pt,
    auto_triggers,
    style_assist_key,
    negative_base,
    anatomy_boost,
    use_family_tags,
    lora_2="none", weight_2=.85, triggers_2=True, lora_3="none", weight_3=.85, triggers_3=True, lora_4="none", weight_4=.85, triggers_4=True,
) -> Tuple[str, str, str, str]:
    """Monta e traduz a prévia editável sem iniciar geração na GPU."""
    ckpt = LIBRARY.get_checkpoint(ckpt_id)
    lora = LIBRARY.get_lora(lora_id)
    extras = resolve_mix(lora_id, (lora_2, weight_2, triggers_2, lora_3, weight_3, triggers_3, lora_4, weight_4, triggers_4))
    pos, neg = compose_structured_prompt(
        character_text=character_prompt,
        scene_action_text=scene_action_prompt,
        environment_text=environment_prompt,
        positive_tech_text=positive_tech_prompt,
        negative_base=negative_base,
        checkpoint_family=ckpt["family"],
        lora_triggers=mix_triggers(lora, auto_triggers, extras),
        use_lora_triggers=True,
        use_family_tags=bool(use_family_tags),
        translate_pt_en=bool(translate_pt),
        batch_translator_fn=lambda blocks: translate_creation(blocks, translate_pt),
        style_key=style_assist_key,
        anatomy_boost=bool(anatomy_boost),
        anatomy_boost_text=ANATOMY_NEGATIVE_BOOST,
    )
    active = ENGINE.pipe if ENGINE.model_id == ckpt["source"] else None
    badge = token_summary(estimate_prompt_tokens(active, pos, neg))
    return pos, neg, badge, get_recent_logs()


def refine_faces_in_image(
    img: Image.Image,
    prompt: str,
    negative_prompt: str,
    steps: int,
    cfg: float,
    seed: int,
    face_strength: float = 0.38,
    cancel_event=None,
) -> Tuple[Image.Image, int]:
    boxes = detect_faces_boxes(img)
    if not boxes:
        return img, 0

    inpaint_pipe = ENGINE.get_inpaint_pipe()
    result = img.convert("RGB").copy()
    iw, ih = result.size
    face_prompt = f"detailed realistic face, clear natural eyes, sharp focus, authentic skin texture, {prompt[:180]}"
    eff_steps = _safe_inpaint_steps(min(int(steps), 24), face_strength)

    count = 0
    for idx, (x, y, w, h) in enumerate(boxes):
        if cancel_event is not None and cancel_event.is_set():
            break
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

        count += 1
    return result, count


def run_txt2img(
    ckpt_id,
    lora_id,
    lora_weight,
    quality_profile,
    res_key,
    num_images,
    character_prompt,
    scene_action_prompt,
    environment_prompt,
    positive_tech_prompt,
    translate_pt,
    auto_triggers,
    style_assist_key,
    use_edited_final,
    edited_pos_prompt,
    edited_neg_prompt,
    # Controles tecnicos vindos da Aba 6
    manual_accel,
    manual_sampler,
    manual_steps,
    manual_cfg,
    seed,
    negative_base,
    anatomy_boost,
    use_family_tags,
    custom_w,
    custom_h,
    manual_face_fix,
    face_strength,
    img_format,
    img_quality,
    use_offload,
    use_vae_fp16_fix,
    compare_lora=False,
    lora_2="none", weight_2=.85, triggers_2=True, lora_3="none", weight_3=.85, triggers_3=True, lora_4="none", weight_4=.85, triggers_4=True,
    progress=gr.Progress(track_tqdm=False),
    request: gr.Request = None,
) -> Generator:
    session = getattr(request, "session_hash", None)
    cancel = start_job(session)
    t_start = time.time()
    gallery_items = []
    batch_meta = []
    final_prompt = (edited_pos_prompt or "").strip()
    final_negative = (edited_neg_prompt or "").strip()
    token_badge = ""

    try:
        ckpt = LIBRARY.get_checkpoint(ckpt_id)
        lora = LIBRARY.get_lora(lora_id)

        extras = resolve_mix(lora_id, (lora_2, weight_2, triggers_2, lora_3, weight_3, triggers_3, lora_4, weight_4, triggers_4))
        if compare_lora and not lora:
            raise ValueError("Selecione um LoRA para comparar pesos.")
        if use_edited_final and not final_prompt:
            raise ValueError("Preencha o positivo final ou desative o uso do prompt editado.")
        if bool(use_edited_final) and final_prompt:
            ui_log("Usando Prompt Final editado manualmente pelo usuário.")
        else:
            if not any(
                (x or "").strip()
                for x in (character_prompt, scene_action_prompt, environment_prompt, positive_tech_prompt)
            ):
                yield (
                    [],
                    "Aviso: preencha ao menos uma das caixas de prompt (ou ative o Prompt Final Editado).",
                    [],
                    final_prompt,
                    final_negative,
                    "",
                    get_recent_logs(),
                )
                return

            yield [], "Preparando texto…" if translate_pt == "off" else "Montando e traduzindo o prompt…", [], final_prompt, final_negative, "", get_recent_logs()
            final_prompt, final_negative = compose_structured_prompt(
                character_text=character_prompt,
                scene_action_text=scene_action_prompt,
                environment_text=environment_prompt,
                positive_tech_text=positive_tech_prompt,
                negative_base=negative_base,
                checkpoint_family=ckpt["family"],
                lora_triggers=mix_triggers(lora, auto_triggers, extras),
                use_lora_triggers=True,
                use_family_tags=bool(use_family_tags),
                translate_pt_en=bool(translate_pt),
                batch_translator_fn=lambda blocks: translate_creation(blocks, translate_pt),
                style_key=style_assist_key,
                anatomy_boost=bool(anatomy_boost),
                anatomy_boost_text=ANATOMY_NEGATIVE_BOOST,
            )

        accel_mode, eff_sampler, eff_steps, eff_cfg, eff_face_fix = _resolve_profile_params(
            quality_profile, manual_accel, manual_sampler, manual_steps, manual_cfg, manual_face_fix
        )

        if res_key == "custom":
            width, height = snap64(custom_w), snap64(custom_h)
        else:
            width, height = RESOLUTIONS.get(res_key, (1024, 1024))

        if cancel.is_set():
            raise InterruptedError("Geração cancelada.")
        first_weight = .4 if compare_lora else lora_weight
        preparation = load_with_status(cancel, ckpt_id, lora_id, first_weight, accel_mode, eff_sampler,
                                       bool(use_offload), bool(use_vae_fp16_fix), False, extras)
        while True:
            try:
                msg = next(preparation)
            except StopIteration as done:
                pipe, ckpt, lora, lora_msg = done.value
                break
            yield [], msg, [], final_prompt, final_negative, "", get_recent_logs()

        stats = estimate_prompt_tokens(pipe, final_prompt, final_negative)
        token_badge = token_summary(stats, eff_cfg)
        if stats["estimated"]:
            raise ValueError("Não foi possível contar os tokens do modelo. Confira os encoders CLIP.")
        if max(stats["pos"], stats["neg"] if eff_cfg > 1 else 0) > stats["max_tokens"]:
            raise ValueError(f"{token_badge}. Reduza o texto para gerar sem cortes.")
        if cancel.is_set():
            yield [], "Cancelado antes da geração.", [], final_prompt, final_negative, token_badge, get_recent_logs()
            return

        progress(0.12, desc=f"Codificando prompt ({stats['pos']} tokens / {stats['chunks']} bloco(s))...")
        seed_val = int(seed) if seed is not None else -1
        base_seed = seed_val if seed_val >= 0 else random.randint(0, 2**31 - 1)
        total = 3 if compare_lora else int(num_images)
        p_kwargs = build_prompt_kwargs(pipe, final_prompt, final_negative, eff_cfg)
        if total > 1 and not compare_lora and "prompt" in p_kwargs:
            with torch.inference_mode():
                pos, neg, pooled, neg_pooled = pipe.encode_prompt(
                    **p_kwargs, do_classifier_free_guidance=eff_cfg > 1
                )
            p_kwargs = dict(prompt_embeds=pos, pooled_prompt_embeds=pooled)
            if eff_cfg > 1:
                p_kwargs.update(negative_prompt_embeds=neg, negative_pooled_prompt_embeds=neg_pooled)
        prep_time = time.time() - t_start
        ui_log(f"Preparação em {prep_time:.1f}s. {eff_sampler}, CFG {eff_cfg}, {eff_steps} passos.")

        yield (
            gallery_items,
            f"Iniciando geração ({total} imagem(ns), {eff_steps} passos, {width}x{height})...",
            batch_meta,
            final_prompt,
            final_negative,
            token_badge,
            get_recent_logs(),
        )

        for i in range(total):
            if cancel.is_set():
                ui_log(f"Lote interrompido pelo usuário após {len(gallery_items)}/{total} imagens.")
                yield (
                    gallery_items,
                    f"Lote interrompido após {len(gallery_items)}/{total} imagens.",
                    batch_meta,
                    final_prompt,
                    final_negative,
                    token_badge,
                    get_recent_logs(),
                )
                return

            cur_seed = base_seed if compare_lora else base_seed + i
            if compare_lora:
                lora_weight = (.4, .7, 1.0)[i]
                if i:
                    lora_msg = ENGINE.ensure_lora(accel_mode, lora["source"], lora_weight, lora["name"], extras)
                    p_kwargs = build_prompt_kwargs(pipe, final_prompt, final_negative, eff_cfg)
            t_img = time.time()
            gen = torch.Generator(device=ENGINE.device).manual_seed(cur_seed)
            pipe._interrupt = False
            step_cb = _make_step_callback(progress, i, total, eff_steps, t_img, label="Imagem", cancel_event=cancel)

            with torch.inference_mode():
                out_pipe = pipe(
                    width=width,
                    height=height,
                    num_inference_steps=eff_steps,
                    guidance_scale=eff_cfg,
                    generator=gen,
                    callback_on_step_end=step_cb,
                    callback_on_step_end_tensor_inputs=[],
                    **p_kwargs,
                )

            if cancel.is_set() or getattr(pipe, "_interrupt", False):
                ui_log("Geração interrompida no meio dos passos pelo usuário.")
                yield (
                    gallery_items,
                    f"Interrompido durante a imagem {i + 1}/{total}.",
                    batch_meta,
                    final_prompt,
                    final_negative,
                    token_badge,
                    get_recent_logs(),
                )
                return

            img = out_pipe.images[0]

            faces_fixed = 0
            if eff_face_fix:
                progress((i + 0.96) / total, desc=f"Refinando rostos na imagem {i + 1}/{total}...")
                img, faces_fixed = refine_faces_in_image(
                    img, final_prompt, final_negative, eff_steps, eff_cfg, cur_seed, float(face_strength), cancel
                )

            if cancel.is_set():
                yield gallery_items, "Refino cancelado.", batch_meta, final_prompt, final_negative, token_badge, get_recent_logs()
                return
            meta = {
                "sampler": eff_sampler,
                "acceleration": accel_mode,
                "face_fix": eff_face_fix,
                "face_strength": float(face_strength),
                "negative_active": eff_cfg > 1,
                "offload": ENGINE.use_offload,
                "vae_fp16_fix": ENGINE.use_vae_fp16_fix,
                "loras": [
                    {key: item[key] for key in ("id", "name", "family", "weight", "use_triggers")}
                    for item in ([dict(lora, weight=float(lora_weight), use_triggers=bool(auto_triggers))] if lora else []) + extras
                ],
                "lora_source": lora["source"] if lora else None,
                "mode": "txt2img",
                "checkpoint": ckpt["name"],
                "checkpoint_family": ckpt["family"],
                "checkpoint_source": ckpt["source"],
                "lora": lora["name"] if lora else "Nenhum",
                "lora_family": lora.get("family", "") if lora else "",
                "lora_weight": float(lora_weight) if lora else 0.0,
                "peft_layers": ENGINE.active_peft_layers,
                "profile": quality_profile,
                "edited_final_override": bool(use_edited_final),
                "prompt_parts": {
                    "character": character_prompt,
                    "scene_action": scene_action_prompt,
                    "environment": environment_prompt,
                    "positive_tech": positive_tech_prompt,
                },
                "final_prompt": final_prompt,
                "final_negative": final_negative,
                "tokens": stats,
                "width": width,
                "height": height,
                "steps": eff_steps,
                "cfg": eff_cfg,
                "seed": cur_seed,
                "faces_fixed": faces_fixed,
            }
            path = save_output_image(
                img, ENGINE.output_dir, f"img_{time.time_ns()}", cur_seed, img_format, int(img_quality), meta
            )
            elapsed_img = time.time() - t_img
            caption = f"Seed: {cur_seed} | {elapsed_img:.1f}s" + (
                f" | Rostos: {faces_fixed}" if faces_fixed else ""
            )
            if compare_lora:
                caption = f"LoRA {lora_weight:.2f} · {caption}"
            gallery_items.append((path, caption))
            batch_meta.append({"path": path, "seed": cur_seed})

            status = (
                f"Gerada {i + 1}/{total} ({time.time() - t_start:.1f}s total) | Seed: {cur_seed} | "
                f"{width}x{height} | {eff_steps}p CFG {eff_cfg:g} {eff_sampler} | {lora_msg}"
            )
            ui_log(f"Imagem {i + 1}/{total} concluída em {elapsed_img:.1f}s (seed {cur_seed}).")
            yield (
                gallery_items,
                status,
                batch_meta,
                final_prompt,
                final_negative,
                token_badge,
                get_recent_logs(),
            )

        progress(1.0, desc="Concluído!")

    except InterruptedError as exc:
        yield gallery_items, str(exc), batch_meta, final_prompt, final_negative, token_badge, get_recent_logs()
    except torch.cuda.OutOfMemoryError:
        ENGINE.unload_all()
        ui_log("ERRO DE VRAM (OOM) — modelos descarregados.", "ERROR")
        yield (
            gallery_items,
            "ERRO DE VRAM (OOM): Reduza a resolução ou ative CPU Offload na Aba 6.",
            batch_meta,
            final_prompt,
            final_negative,
            token_badge,
            get_recent_logs(),
        )
    except Exception as exc:
        tb = traceback.format_exc()
        ui_log(f"ERRO Txt2Img: {type(exc).__name__}: {exc}", "ERROR")
        if not isinstance(exc, ValueError):
            print(tb, flush=True)
        yield (
            gallery_items,
            f"{type(exc).__name__} · {str(exc)[:360]}",
            batch_meta,
            final_prompt,
            final_negative,
            token_badge,
            get_recent_logs(),
        )
    finally:
        finish_job(session, cancel)
        torch.cuda.empty_cache()


def run_edit_inpaint(
    editor_val,
    edit_mode,
    ckpt_id,
    lora_id,
    lora_weight,
    prompt,
    translate_pt,
    strength,
    mask_blur,
    face_fix,
    manual_accel,
    manual_sampler,
    manual_steps,
    manual_cfg,
    seed,
    negative_base,
    anatomy_boost,
    img_format,
    img_quality,
    use_offload,
    use_vae_fp16_fix,
    progress=gr.Progress(track_tqdm=False),
):
    try:
        base_img, mask_img = extract_editor_image_and_mask(editor_val)
        if base_img is None:
            return [], "Suba uma imagem (ou envie uma da galeria) antes de editar."
        if not prompt or not prompt.strip():
            return [], "Digite o que deseja gerar ou alterar."
        if edit_mode == "inpaint" and mask_img is None:
            return [], "Modo Inpaint selecionado, mas nenhuma área foi pintada com o pincel."

        progress(0.05, desc="Preparando modelo para edição...")
        eff_sampler = "euler_trailing" if manual_accel in ("lightning_4", "lightning_8") else manual_sampler
        eff_cfg = min(float(manual_cfg), 2.5) if manual_accel in ("lightning_4", "lightning_8") else float(manual_cfg)
        prompt_en = translate_text_pt_en(prompt) if translate_pt else prompt.strip()
        neg_final = f"{negative_base}, {ANATOMY_NEGATIVE_BOOST}" if anatomy_boost else negative_base

        _, ckpt, _, lora_msg = _prepare_model_and_lora(
            ckpt_id, lora_id, lora_weight, manual_accel, eff_sampler, bool(use_offload), bool(use_vae_fp16_fix)
        )

        base_prepared = prepare_sdxl_image(base_img, max_side=1024)
        w, h = base_prepared.size
        seed_val = int(seed) if seed is not None else -1
        cur_seed = seed_val if seed_val >= 0 else random.randint(0, 2**31 - 1)
        gen = torch.Generator(device="cuda").manual_seed(cur_seed)
        eff_steps = _safe_inpaint_steps(int(manual_steps), float(strength))
        real_steps = max(int(eff_steps * float(strength)), 1)
        t0 = time.time()
        step_cb = _make_step_callback(progress, 0, 1, real_steps, t0, label="Edição")

        if edit_mode == "inpaint":
            sub_pipe = ENGINE.get_inpaint_pipe()
            mask_resized = mask_img.resize((w, h), Image.LANCZOS)
            mask_for_pipe = (
                mask_resized.filter(ImageFilter.GaussianBlur(radius=int(mask_blur)))
                if int(mask_blur) > 0
                else mask_resized
            )
            p_kwargs = build_prompt_kwargs(sub_pipe, prompt_en, neg_final, eff_cfg)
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
                    callback_on_step_end=step_cb,
                    callback_on_step_end_tensor_inputs=[],
                    **p_kwargs,
                ).images[0]
            out = composite_masked(base_prepared, out, mask_resized, blur_px=max(int(mask_blur) // 2, 4))
        else:
            sub_pipe = ENGINE.get_img2img_pipe()
            p_kwargs = build_prompt_kwargs(sub_pipe, prompt_en, neg_final, eff_cfg)
            with torch.inference_mode():
                out = sub_pipe(
                    image=base_prepared,
                    strength=float(strength),
                    num_inference_steps=eff_steps,
                    guidance_scale=eff_cfg,
                    generator=gen,
                    callback_on_step_end=step_cb,
                    callback_on_step_end_tensor_inputs=[],
                    **p_kwargs,
                ).images[0]

        faces_fixed = 0
        if face_fix:
            progress(0.95, desc="Refinando rostos...")
            out, faces_fixed = refine_faces_in_image(out, prompt_en, neg_final, int(manual_steps), eff_cfg, cur_seed)

        meta = {
            "mode": edit_mode,
            "checkpoint": ckpt["name"],
            "prompt": prompt_en,
            "strength": float(strength),
            "seed": cur_seed,
            "size": [w, h],
        }
        path = save_output_image(
            out, ENGINE.output_dir, f"edit_{int(time.time())}", cur_seed, img_format, int(img_quality), meta
        )
        progress(1.0, desc="Edição concluída!")
        status = f"Edição ({edit_mode}) em {time.time() - t0:.1f}s | Seed: {cur_seed} | {lora_msg}"
        if faces_fixed:
            status += f" | Rostos: {faces_fixed}"
        return [(path, f"{edit_mode} | Seed: {cur_seed}")], status

    except Exception as exc:
        tb = traceback.format_exc()
        ui_log(f"ERRO Edit/Inpaint: {type(exc).__name__}: {exc}", "ERROR")
        return [], f"ERRO: {type(exc).__name__}: {exc}\n\n{tb[-700:]}"
    finally:
        torch.cuda.empty_cache()


def run_ip_adapter_generation(
    ref_mode,
    ref_image,
    auto_crop,
    ip_scale,
    target_editor,
    target_strength,
    ckpt_id,
    lora_id,
    lora_weight,
    prompt,
    translate_pt,
    res_key,
    manual_accel,
    manual_sampler,
    manual_steps,
    manual_cfg,
    seed,
    negative_base,
    anatomy_boost,
    img_format,
    img_quality,
    use_offload,
    use_vae_fp16_fix,
    progress=gr.Progress(track_tqdm=False),
):
    try:
        if ref_image is None:
            return [], "Suba uma imagem de referência (rosto, pessoa, carro ou objeto)."
        if not prompt or not prompt.strip():
            return [], "Digite o prompt da cena desejada."

        progress(0.05, desc="Carregando modelo + IP-Adapter...")
        eff_sampler = "euler_trailing" if manual_accel in ("lightning_4", "lightning_8") else manual_sampler
        eff_cfg = min(float(manual_cfg), 2.5) if manual_accel in ("lightning_4", "lightning_8") else float(manual_cfg)
        prompt_en = translate_text_pt_en(prompt) if translate_pt else prompt.strip()
        neg_final = f"{negative_base}, {ANATOMY_NEGATIVE_BOOST}" if anatomy_boost else negative_base

        pipe, ckpt, _, _ = _prepare_model_and_lora(
            ckpt_id, lora_id, lora_weight, manual_accel, eff_sampler, bool(use_offload), bool(use_vae_fp16_fix), keep_ip_adapter=True
        )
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
            eff_steps = _safe_inpaint_steps(int(manual_steps), float(target_strength))
            step_cb = _make_step_callback(progress, 0, 1, max(int(eff_steps * float(target_strength)), 1), t0, label="Ref")
            p_kwargs = build_prompt_kwargs(sub_pipe, prompt_en, neg_final, eff_cfg)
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
                    callback_on_step_end=step_cb,
                    callback_on_step_end_tensor_inputs=[],
                    **p_kwargs,
                ).images[0]
            out = composite_masked(bg_prep, out, m_res, blur_px=8)
            mode_label = f"Inpaint + IP-Adapter ({ref_mode})"
        elif target_bg is not None:
            sub_pipe = ENGINE.get_img2img_pipe()
            bg_prep = prepare_sdxl_image(target_bg, max_side=1024)
            w, h = bg_prep.size
            eff_steps = _safe_inpaint_steps(int(manual_steps), float(target_strength))
            step_cb = _make_step_callback(progress, 0, 1, max(int(eff_steps * float(target_strength)), 1), t0, label="Ref")
            p_kwargs = build_prompt_kwargs(sub_pipe, prompt_en, neg_final, eff_cfg)
            with torch.inference_mode():
                out = sub_pipe(
                    image=bg_prep,
                    ip_adapter_image=ref_pil,
                    strength=float(target_strength),
                    num_inference_steps=eff_steps,
                    guidance_scale=eff_cfg,
                    generator=gen,
                    callback_on_step_end=step_cb,
                    callback_on_step_end_tensor_inputs=[],
                    **p_kwargs,
                ).images[0]
            mode_label = f"Img2Img + IP-Adapter ({ref_mode})"
        else:
            w, h = RESOLUTIONS.get(res_key, (1024, 1024))
            step_cb = _make_step_callback(progress, 0, 1, int(manual_steps), t0, label="Ref")
            p_kwargs = build_prompt_kwargs(pipe, prompt_en, neg_final, eff_cfg)
            with torch.inference_mode():
                out = pipe(
                    ip_adapter_image=ref_pil,
                    width=w,
                    height=h,
                    num_inference_steps=int(manual_steps),
                    guidance_scale=eff_cfg,
                    generator=gen,
                    callback_on_step_end=step_cb,
                    callback_on_step_end_tensor_inputs=[],
                    **p_kwargs,
                ).images[0]
            mode_label = f"Nova Cena + IP-Adapter ({ref_mode})"

        meta = {
            "mode": mode_label,
            "checkpoint": ckpt["name"],
            "ip_scale": float(ip_scale),
            "prompt": prompt_en,
            "seed": cur_seed,
        }
        path = save_output_image(
            out, ENGINE.output_dir, f"ref_{int(time.time())}", cur_seed, img_format, int(img_quality), meta
        )
        progress(1.0, desc="Concluído!")
        return [(path, f"{mode_label} | Seed: {cur_seed}")], (
            f"{mode_label} concluído em {time.time() - t0:.1f}s | Seed: {cur_seed} | Fidelidade: {ip_scale}"
        )

    except Exception as exc:
        tb = traceback.format_exc()
        ui_log(f"ERRO IP-Adapter: {type(exc).__name__}: {exc}", "ERROR")
        return [], f"ERRO: {type(exc).__name__}: {exc}\n\n{tb[-700:]}"
    finally:
        torch.cuda.empty_cache()


def run_multi_subject_composer(
    scene_prompt,
    layout_mode,
    subject_a,
    subject_b,
    zone_strength,
    res_key,
    face_fix,
    translate_pt,
    ckpt_id,
    lora_id,
    lora_weight,
    manual_accel,
    manual_sampler,
    manual_steps,
    manual_cfg,
    seed,
    negative_base,
    anatomy_boost,
    img_format,
    img_quality,
    use_offload,
    use_vae_fp16_fix,
    progress=gr.Progress(track_tqdm=False),
) -> Generator:
    results = []
    try:
        if not (subject_a or "").strip() or not (subject_b or "").strip():
            yield [], "Preencha as descrições do Sujeito A e do Sujeito B."
            return

        eff_sampler = "euler_trailing" if manual_accel in ("lightning_4", "lightning_8") else manual_sampler
        eff_cfg = min(float(manual_cfg), 2.5) if manual_accel in ("lightning_4", "lightning_8") else float(manual_cfg)
        neg_final = f"{negative_base}, {ANATOMY_NEGATIVE_BOOST}" if anatomy_boost else negative_base
        w, h = RESOLUTIONS.get(res_key, (1152, 896))

        if translate_pt:
            sc_en, sa_en, sb_en = translate_batch_pt_en([scene_prompt or "", subject_a or "", subject_b or ""])
        else:
            sc_en, sa_en, sb_en = (scene_prompt or "").strip(), subject_a.strip(), subject_b.strip()

        seed_val = int(seed) if seed is not None else -1
        cur_seed = seed_val if seed_val >= 0 else random.randint(0, 2**31 - 1)
        t0 = time.time()

        progress(0.05, desc="Etapa 1/3: Gerando base unificada...")
        yield [], "Etapa 1/3: Gerando layout base unificado..."

        pipe, ckpt, _, _ = _prepare_model_and_lora(
            ckpt_id, lora_id, lora_weight, manual_accel, eff_sampler, bool(use_offload), bool(use_vae_fp16_fix)
        )

        pos_hint = {
            "left_right": f"On the left side: {sa_en}. On the right side: {sb_en}.",
            "center_bg": f"In the foreground center: {sa_en}. In the background: {sb_en}.",
            "top_bottom": f"In the upper part: {sa_en}. In the lower part: {sb_en}.",
        }[layout_mode]

        base_prompt = f"{sc_en}, {pos_hint}" if sc_en else pos_hint
        p_base = build_prompt_kwargs(pipe, base_prompt, neg_final, eff_cfg)
        gen = torch.Generator(device="cuda").manual_seed(cur_seed)
        cb1 = _make_step_callback(progress, 0, 3, int(manual_steps), time.time(), label="Etapa")

        with torch.inference_mode():
            base_img = pipe(
                width=w,
                height=h,
                num_inference_steps=int(manual_steps),
                guidance_scale=eff_cfg,
                generator=gen,
                callback_on_step_end=cb1,
                callback_on_step_end_tensor_inputs=[],
                **p_base,
            ).images[0]

        results.append((base_img, "1. Base Unificada"))
        yield results, "Etapa 2/3: Refinando isoladamente o Sujeito A..."

        inpaint_pipe = ENGINE.get_inpaint_pipe()
        eff_inpaint_steps = _safe_inpaint_steps(int(manual_steps), float(zone_strength))
        real_inpaint_steps = max(int(eff_inpaint_steps * float(zone_strength)), 1)

        mask_a = create_zone_mask(w, h, layout_mode, "A")
        prompt_a = f"{sa_en}, {sc_en}" if sc_en else sa_en
        p_a = build_prompt_kwargs(inpaint_pipe, prompt_a, neg_final, eff_cfg)
        cb2 = _make_step_callback(progress, 1, 3, real_inpaint_steps, time.time(), label="Etapa")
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
                callback_on_step_end=cb2,
                callback_on_step_end_tensor_inputs=[],
                **p_a,
            ).images[0]
        step_a_img = composite_masked(base_img, img_a, mask_a, blur_px=0)
        results.append((step_a_img, "2. Após Refino Zona A"))
        yield results, "Etapa 3/3: Refinando isoladamente o Sujeito B..."

        mask_b = create_zone_mask(w, h, layout_mode, "B")
        prompt_b = f"{sb_en}, {sc_en}" if sc_en else sb_en
        p_b = build_prompt_kwargs(inpaint_pipe, prompt_b, neg_final, eff_cfg)
        cb3 = _make_step_callback(progress, 2, 3, real_inpaint_steps, time.time(), label="Etapa")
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
                callback_on_step_end=cb3,
                callback_on_step_end_tensor_inputs=[],
                **p_b,
            ).images[0]
        final_img = composite_masked(step_a_img, img_b, mask_b, blur_px=0)

        faces_fixed = 0
        if face_fix:
            progress(0.96, desc="Refinando rostos...")
            final_img, faces_fixed = refine_faces_in_image(
                final_img, f"{sa_en}, {sb_en}", neg_final, int(manual_steps), eff_cfg, cur_seed
            )

        meta = {
            "mode": "multi_subject",
            "checkpoint": ckpt["name"],
            "layout": layout_mode,
            "scene": sc_en,
            "subject_a": sa_en,
            "subject_b": sb_en,
            "seed": cur_seed,
        }
        path = save_output_image(
            final_img, ENGINE.output_dir, f"multi_{int(time.time())}", cur_seed, img_format, int(img_quality), meta
        )
        results.append((path, f"3. Final Multi-Sujeito (Seed: {cur_seed})"))
        progress(1.0, desc="Multi-Sujeito concluído!")
        status = f"Multi-Sujeito concluído em {time.time() - t0:.1f}s | Seed: {cur_seed}"
        if faces_fixed:
            status += f" | Rostos: {faces_fixed}"
        yield results, status

    except Exception as exc:
        tb = traceback.format_exc()
        ui_log(f"ERRO Multi-Sujeito: {type(exc).__name__}: {exc}", "ERROR")
        yield results, f"ERRO: {type(exc).__name__}: {exc}\n\n{tb[-700:]}"
    finally:
        torch.cuda.empty_cache()
