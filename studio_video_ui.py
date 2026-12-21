"""Interface otimizada da Aba Vídeo V5.4 — Foco em Wan 2.2 e MiniMax H3, pré-carga no topo, LoRAs agrupadas/editáveis e Prompt Final editável."""
from pathlib import Path
from typing import Any, List, Optional

import gradio as gr
import torch
import imageio.v2 as io
from PIL import Image

from studio_core import translate_text_pt_en, start_job, finish_job
from studio_download import monitor, report, inspect_repo
from studio_core import weights_root, download_with_curl, ENGINE, CACHE_DIR
from studio_civitai import store_upload, validate_transformer
from studio_download import DOWNLOADS
from studio_video_core import download_video_model, MINIMAX
from studio_guard import choose_plan
from studio_video_core import cached_video_model, resolve
from studio_library import LIBRARY, VIDEO_LORA_GROUP_CHOICES
from studio_video_core import (
    ENABLE_8BIT_QUANTIZATION,
    ENABLE_FLASH_ATTN2,
    ENABLE_TORCH_COMPILE,
    FORCE_FP16_VAE,
    MODELS,
    VIDEO_ENGINE,
    WAN,
    format_vram_markdown,
    get_video_model_choices,
    release,
)
from studio_video_library import (
    VIDEO_LORA_FAMILY_CHOICES,
    get_all_video_lora_groups,
    get_choices_for_model,
    get_video_lora_edit_fields,
    get_video_lora_hint,
    get_video_target_model_choices,
)
from studio_video_models import VideoModelFamily, get_model_spec, resolve_model_key
from studio_video_pipelines import (
    build_video_preview_prompt,
    build_video_structured_prompt,
    check,
    spec as dimensions_for,
    interrupt,
    listing,
    pick,
    preview,
    restore,
    run,
)
from studio_video_presets import (
    ALL_NEGATIVES,
    PROMPT_TEMPLATES,
    get_camera_choices,
    get_environment_labels,
    get_lighting_labels,
    get_negative_choices,
    get_profile_choices,
    get_style_labels,
)
from studio_video_tools import tools_tab
from studio_wildcards import WILDCARD_MANAGER, expand_wildcards, insert_wildcard_buttons


# ============================================================
# FUNÇÕES AUXILIARES DA ABA VÍDEO V5.4
# ============================================================

def video_transfer_status(name):
    spec = get_model_spec(name)
    job = DOWNLOADS.snapshot().get(spec.repo_id)
    if job:
        state, detail, _ = job
        return f"**{state}** · {detail}", gr.update(active=DOWNLOADS.busy(spec.repo_id))
    return ("Modelo original em disco." if cached_video_model(name) else "Modelo original sob demanda."), gr.update(active=False)


def queue_video(name):
    spec = get_model_spec(name)
    if not cached_video_model(name):
        DOWNLOADS.enqueue(spec.repo_id, spec.display_name, lambda: download_video_model(name))
    return video_transfer_status(name)


def stop_transfer(name):
    DOWNLOADS.cancel(get_model_spec(name).repo_id)
    return video_transfer_status(name)


def import_transformer(name, url, upload, request: gr.Request = None, progress: gr.Progress = gr.Progress()):
    if name not in (WAN, MINIMAX):
        raise gr.Error("Checkpoint avulso disponível para Wan 2.2 TI2V 5B e MiniMax H3.")
    if bool((url or "").strip()) == bool(upload):
        raise gr.Error("Escolha uma origem, link ou arquivo.")
    session = getattr(request, "session_hash", None)
    event = start_job(session)
    try:
        with monitor(event, lambda msg, frac: progress(frac or 0, desc=msg)):
            if upload:
                path = store_upload(upload)
            else:
                from studio_video_library import _validate_remote_url
                path = download_with_curl(_validate_remote_url(url), CACHE_DIR, ENGINE.civitai_token, ENGINE.civitai_red_token)
            report("Verificando checkpoint")
            validate_transformer(path, get_model_spec(name).family.value)
            return {name: path}, f"**Checkpoint externo selecionado** · {Path(path).name}. A pré-carga completa os componentes."
    except InterruptedError:
        return gr.skip(), "Download interrompido."
    except ValueError as exc:
        raise gr.Error(str(exc)) from None
    finally:
        finish_job(session, event)


def forecast(name, image, profile, layout, duration, checkpoint=None):
    try:
        resolve(name, bool(image))
        spec = get_model_spec(name)
        w, h, frames, _, fps = dimensions_for(name, profile, layout, None, duration)
        loaded = VIDEO_ENGINE.pipe is not None and VIDEO_ENGINE.model_key == name
        variant = (checkpoint or {}).get(name, "")
        loaded = loaded and VIDEO_ENGINE.variant == variant
        _, plan = choose_plan(spec, w, h, frames, loaded)
        status = "Pesos locais" if loaded or cached_video_model(name) else inspect_repo(
            spec.repo_id, weights_root(), spec.exclude_download_prefixes, bool(variant))
        return f"**{w}×{h} · {frames} quadros · {frames/fps:.1f}s** · {status}  \n{plan}"
    except Exception as exc:
        return f"Verificação interrompida · {exc}"


def preload(name: str, image: Optional[str], profile_key: str = "standard_5s",
            automatic: bool = True, request: gr.Request = None, progress: gr.Progress = gr.Progress(), checkpoint=None):
    spec = get_model_spec(name)
    session = getattr(request, "session_hash", None)
    event = start_job(session)
    try:
        with monitor(event, lambda msg, frac: progress(frac if frac is not None else 0, desc=msg)):
            w, h, frames, _, _ = dimensions_for(name, profile_key, "Automático", None, 0)
            low, _ = choose_plan(spec, w, h, frames)
            if VIDEO_ENGINE.pipe is None or VIDEO_ENGINE.model_key != name:
                VIDEO_ENGINE.economical = bool(automatic and low)
            for attempt in range(2):
                report()
                try:
                    path = (checkpoint or {}).get(name, "")
                    if path:
                        VIDEO_ENGINE.load_model(name, bool(image), path)
                    else:
                        VIDEO_ENGINE.load_model(name, bool(image))
                    report()
                    return f"**{spec.display_name}** pronto.", format_vram_markdown(name, profile_key)
                except (MemoryError, torch.cuda.OutOfMemoryError):
                    if attempt or not automatic or VIDEO_ENGINE.economical:
                        raise gr.Error("Memória insuficiente para a pré-carga. Pesos preservados em disco.") from None
                release()
                VIDEO_ENGINE.economical = True
    except InterruptedError:
        release()
        return "Pré-carga interrompida.", format_vram_markdown(name, profile_key)
    finally:
        finish_job(session, event)


def unload_video_gpu(name: str, profile_key: str = "standard_5s"):
    msg = release()
    return f"🧹 {msg}", format_vram_markdown(name, profile_key)


def selected_image(path: str, batch: list):
    """Envia imagem selecionada na galeria da Aba 1 para a Aba Vídeo e abre o painel de imagem."""
    if not path and batch:
        first = batch[0]
        path = first.get("path", "") if isinstance(first, dict) else str(first)
    if not path or not Path(path).is_file():
        raise gr.Error("Gere ou selecione uma imagem na galeria antes de enviar para Vídeo.")
    return path, gr.update(open=True), gr.update(selected="video")


def _unwrap_gallery_path(entry: Any) -> str:
    if isinstance(entry, (list, tuple)) and entry:
        entry = entry[0]
    if isinstance(entry, dict):
        if "path" in entry and entry["path"]:
            return str(entry["path"])
        inner = entry.get("image")
        if isinstance(inner, dict) and inner.get("path"):
            return str(inner["path"])
        if isinstance(inner, str):
            return inner
    return str(entry or "")


def edited_image(items: Optional[List[Any]]):
    """Envia imagem editada da Aba Editar para a Aba Vídeo."""
    if not items:
        raise gr.Error("Aplique uma edição na Aba Editar antes de animar.")
    path = _unwrap_gallery_path(items[0])
    if not path or not Path(path).is_file():
        raise gr.Error("Arquivo da edição não encontrado.")
    return path, gr.update(selected="video")


def extract_frame(video: Optional[str], percent: float):
    """Extrai um quadro percentual do vídeo MP4 e abre na Aba Editar."""
    if not video:
        raise gr.Error("Selecione ou gere um vídeo primeiro.")
    with io.get_reader(video) as reader:
        total = max(reader.count_frames(), 1)
        index = min(max(round((total - 1) * float(percent) / 100.0), 0), total - 1)
        image = Image.fromarray(reader.get_data(index)).convert("RGB")
    return image, gr.update(selected="editor")


def _video_lora_panel_label(l1: Optional[str], l2: Optional[str], l3: Optional[str]):
    count = sum(bool(x and x != "none") for x in (l1, l2, l3))
    return gr.update(label=f"🧩 LoRAs de Vídeo · {count}/3")


def filters(
    name: str,
    path: Optional[str],
    profile_key: str,
    group_filter: str,
    first: Optional[str],
    second: Optional[str],
    third: Optional[str],
):
    """Atualiza metadados do modelo, VRAM, visibilidade do quadro final e LoRAs compatíveis por família/grupo."""
    key = resolve_model_key(name)
    spec = get_model_spec(key)
    mode = "Imagem" if path else "Texto"
    lora_items = [("Nenhum", "none"), *get_choices_for_model(key, mode, group=group_filter or "Todos")]
    compatible = {k: label for label, k in get_choices_for_model(key, mode)}
    valid_keys = {k for _, k in lora_items}

    def _upd(val):
        if val in compatible and val not in valid_keys:
            return gr.update(choices=[*lora_items, (compatible[val], val)], value=val)
        kept = val if (val and val in valid_keys) else "none"
        return gr.update(choices=lora_items, value=kept)

    supported_modes = list(MODELS.get(key, {}).keys())
    parts = [" · ".join(supported_modes) if supported_modes else "Vídeo"]
    if spec:
        parts.append(f"Base {spec.default_resolution[0]}×{spec.default_resolution[1]} / HD {spec.hd_resolution[0]}×{spec.hd_resolution[1]} @ {spec.default_fps}fps")
        if spec.supports_last_frame:
            parts.append("Keyframe Inicial + Final")
        if spec.guidance_distilled:
            parts.append("CFG Destilado (1 passe/step)")
    if mode not in MODELS.get(key, {}):
        parts.append("⚠ remova a foto inicial (somente T2V)" if path else "⚠ requer foto inicial (somente I2V)")

    vram_md = format_vram_markdown(key, profile_key)
    combined_meta = f"**{' · '.join(parts)}**  \n{vram_md}"

    can_last = bool(spec and spec.supports_last_frame)
    last_upd = gr.update(visible=can_last) if can_last else gr.update(visible=False, value=None)
    grp_choices = ["Todos", *get_all_video_lora_groups()]
    eff_grp = group_filter if group_filter in grp_choices else "Todos"
    return (
        combined_meta,
        last_upd,
        gr.update(choices=grp_choices, value=eff_grp),
        _upd(first),
        _upd(second),
        _upd(third),
    )


def on_video_lora_slot_change(lora_key: Optional[str]):
    if not lora_key or lora_key == "none":
        return gr.update(), ""
    default_w, hint_md = get_video_lora_hint(lora_key)
    return default_w, hint_md


def load_quick_lora_editor(lora_key: Optional[str]):
    if not lora_key or lora_key == "none" or lora_key not in LIBRARY.video_loras:
        return (
            gr.update(value=""),
            gr.update(value=VideoModelFamily.WAN.value),
            gr.update(choices=get_video_target_model_choices(), value="Todos da família"),
            gr.update(choices=get_all_video_lora_groups(), value="Geral"),
            gr.update(value="Ambos"),
            gr.update(value=0.75),
            gr.update(value=""),
            "*Selecione um LoRA no Slot 1 para editar seus metadados, triggers, grupo ou família.*",
        )
    nm, _src, fam, tgt, grp, md, trigs, wt, _scope, _notes = get_video_lora_edit_fields(lora_key)
    tgt_choices = get_video_target_model_choices(fam)
    if tgt not in tgt_choices:
        tgt_choices = [*tgt_choices, tgt]
    grp_choices = get_all_video_lora_groups()
    if grp not in grp_choices:
        grp_choices = [*grp_choices, grp]
    return (
        nm,
        fam,
        gr.update(choices=tgt_choices, value=tgt),
        gr.update(choices=grp_choices, value=grp),
        md,
        wt,
        trigs,
        f"Editando LoRA **`{nm}`**.",
    )


def save_quick_lora_editor(
    current_key: Optional[str],
    new_name: str,
    family: str,
    model_target: str,
    group: str,
    mode: str,
    default_weight: float,
    triggers: str,
    active_model: str,
    img_path: Optional[str],
    group_filter: str,
    l2: Optional[str],
    l3: Optional[str],
):
    if not current_key or current_key == "none" or current_key not in LIBRARY.video_loras:
        raise gr.Error("Selecione primeiro um LoRA cadastrado no Slot 1 para editar.")
    existing = LIBRARY.video_loras[current_key]
    saved_key = LIBRARY.edit_video_lora(
        old_key=current_key,
        new_name=new_name,
        source=existing.get("source", ""),
        family=family,
        model_target=model_target,
        group=group,
        mode=mode,
        triggers=triggers,
        default_weight=default_weight,
        scope="both" if existing.get("type") == "both" else "video",
        notes=existing.get("notes", ""),
    )
    updates = filters(active_model, img_path, "standard_5s", group_filter, saved_key, l2, l3)
    _, hint1 = get_video_lora_hint(updates[3]["value"])
    return (
        *updates[2:],
        float(default_weight),
        hint1,
        f"✅ LoRA **`{saved_key}`** atualizado (`{family}` · Grupo `{group}` · `{mode}`).",
    )


TEMPLATE_PLACEHOLDER = ("📋 Aplicar Template...", "")


def apply_template(template_name: Optional[str]):
    """Preenche prompt, câmera, assistentes e negativo a partir de um template."""
    if not template_name or template_name not in PROMPT_TEMPLATES:
        return (gr.update(),) * 7
    t = PROMPT_TEMPLATES[template_name]
    return (
        t.get("prompt", ""),
        t.get("camera", "free"),
        t.get("style", "Livre (sem estilo extra)"),
        t.get("lighting", "Livre"),
        t.get("environment", "Livre"),
        t.get("negative", ALL_NEGATIVES["detailed"]),
        gr.update(value=""),
    )


def expand_prompt_wildcards(prompt: str) -> str:
    return expand_wildcards(prompt or "", WILDCARD_MANAGER)


def apply_structured_to_video(
    character: str,
    action: str,
    environment: str,
    tech: str,
    style: str,
    lighting: str,
    env_preset: str,
    camera_preset: str,
    current_neg: str,
    anatomy_boost: bool,
    translate_pt: bool,
):
    pos, neg_out = build_video_structured_prompt(
        character=character,
        action=action,
        environment=environment,
        tech_details=tech,
        style=style,
        lighting=lighting,
        env_preset=env_preset,
        camera=camera_preset,
        negative_base=current_neg,
        anatomy_boost=bool(anatomy_boost),
        use_family_tags=True,
        translate_pt_en=bool(translate_pt),
        lora_triggers="",
    )
    return pos, neg_out


# ============================================================
# BUILD VIDEO TAB V5.4
# ============================================================

def build_video(shared, tabs, editor, send, edited, selected, batch, edit_gallery, video_tab):
    initial_loras = [("Nenhum", "none"), *get_choices_for_model(WAN, "Texto")]
    initial_meta = (
        f"**Texto · Imagem · Base 832×480 / HD 1280×704 @ 24fps**  \n"
        f"{format_vram_markdown(WAN, 'standard_5s')}"
    )

    with gr.Tabs() as _video_subtabs:
        # ==================== SUB-ABA 1: CRIAR VÍDEO ====================
        with gr.Tab("Criar vídeo", id="video_create"):
            with gr.Row(elem_id="video-workspace", equal_height=False):
                # ---------- COLUNA ESQUERDA: CONTROLES ORGANIZADOS ----------
                with gr.Column(scale=5, min_width=320, elem_id="video-controls"):
                    # 1. Motor + Pré-carregar na GPU
                    with gr.Group():
                        with gr.Row():
                            model = gr.Dropdown(
                                choices=get_video_model_choices(),
                                value=WAN,
                                label="Modelo de vídeo",
                                elem_id="video-model-dd",
                                scale=5,
                                min_width=200,
                            )
                            download_btn = gr.Button("Baixar checkpoint", size="sm", scale=0, min_width=145)
                            warm = gr.Button(
                                "Pré-carregar",
                                size="sm",
                                scale=0,
                                min_width=155,
                                elem_id="video-preload",
                            )
                            free = gr.Button("🧹 Liberar", size="sm", scale=0, min_width=85)
                        support = gr.Markdown(initial_meta, elem_id="model-support")

                    checkpoint = gr.State({})
                    with gr.Row():
                        transfer_msg = gr.Markdown("Baixar salva o modelo original em disco. Pré-carregar prepara o motor.", scale=4)
                        stop_download = gr.Button("Cancelar download", size="sm", scale=1)
                    transfer_timer = gr.Timer(1.5, active=False)
                    for trigger, fn in ((download_btn.click, queue_video), (stop_download.click, stop_transfer),
                                        (transfer_timer.tick, video_transfer_status), (model.change, video_transfer_status)):
                        trigger(fn, model, [transfer_msg, transfer_timer], queue=False, show_progress="hidden")
                    with gr.Accordion("Checkpoint de vídeo do Civitai · opcional", open=False):
                        gr.Markdown("Use o transformer completo FP16/BF16 de Wan 2.2 5B ou MiniMax H3. O VAE isolado e as LoRAs têm funções diferentes.")
                        custom_url = gr.Textbox(label="URL de download ou página com modelVersionId")
                        custom_file = gr.File(label="Ou arquivo .safetensors", file_types=[".safetensors"], height=95)
                        with gr.Row():
                            import_btn = gr.Button("Baixar e selecionar")
                            reset_btn = gr.Button("Usar original")
                    custom_msg = gr.Markdown("")
                    import_btn.click(import_transformer, [model, custom_url, custom_file], [checkpoint, custom_msg], **shared)
                    gr.on([model.change, reset_btn.click], lambda: ({}, "", "", None), outputs=[checkpoint, custom_msg, custom_url, custom_file], queue=False)

                    # 2. LoRAs de Vídeo (Agrupadas + Editáveis)
                    with gr.Accordion("🧩 LoRAs de Vídeo · 0/3", open=False, elem_id="video-lora-panel") as vlora_panel:
                        with gr.Row():
                            vlora_group_dd = gr.Dropdown(
                                choices=["Todos", *get_all_video_lora_groups()],
                                value="Todos",
                                label="Filtrar por Agrupamento / Grupo",
                                scale=4,
                                min_width=180,
                            )
                            refresh_vloras_btn = gr.Button("🔄 Atualizar", size="sm", scale=0, min_width=105)

                        lora_dds: List[gr.Dropdown] = []
                        lora_weights: List[gr.Slider] = []
                        lora_trigs: List[gr.Checkbox] = []
                        lora_hints: List[gr.Markdown] = []

                        for i in range(1, 4):
                            with gr.Row():
                                l_dd = gr.Dropdown(
                                    choices=initial_loras,
                                    value="none",
                                    label=f"LoRA Vídeo {i}",
                                    interactive=True,
                                    scale=4,
                                    min_width=155,
                                )
                                l_w = gr.Slider(
                                    0.05, 1.5, value=0.75, step=0.05, label="Peso", scale=2, min_width=110
                                )
                                l_t = gr.Checkbox(value=True, label="Triggers", scale=0, min_width=84)
                            l_hint = gr.Markdown("")
                            lora_dds.append(l_dd)
                            lora_weights.append(l_w)
                            lora_trigs.append(l_t)
                            lora_hints.append(l_hint)

                        with gr.Accordion("Editar LoRA da posição 1", open=False):
                            with gr.Row():
                                qe_name = gr.Textbox(label="Nome", scale=2)
                                qe_group = gr.Dropdown(
                                    choices=get_all_video_lora_groups(),
                                    value="Geral",
                                    allow_custom_value=True,
                                    label="Grupo",
                                    scale=2,
                                )
                            with gr.Row():
                                qe_family = gr.Dropdown(
                                    choices=VIDEO_LORA_FAMILY_CHOICES[1:],
                                    value=VideoModelFamily.WAN.value,
                                    label="Família",
                                )
                                qe_target = gr.Dropdown(
                                    choices=get_video_target_model_choices(),
                                    value="Todos da família",
                                    allow_custom_value=False,
                                    label="Modelo Específico",
                                )
                                qe_mode = gr.Dropdown(
                                    choices=["Ambos", "Texto", "Imagem"],
                                    value="Ambos",
                                    label="Modalidade",
                                )
                            with gr.Row():
                                qe_triggers = gr.Textbox(
                                    label="Trigger Words (separadas por vírgula)", scale=3
                                )
                                qe_weight = gr.Slider(
                                    0.05, 1.5, value=0.75, step=0.05, label="Peso Padrão", scale=2
                                )
                            qe_save_btn = gr.Button("💾 Salvar Edição do LoRA", variant="secondary", size="sm")
                            qe_status = gr.Markdown(
                                "*Selecione um LoRA no Slot 1 para editar triggers, grupo ou família rapidamente.*"
                            )

                    # 3. Cena, Câmera e Ação Principal
                    prompt = gr.Textbox(
                        label="Cena e Movimento (suporta __wildcards__ e PT→EN)",
                        lines=4,
                        max_lines=10,
                        value="A young adult woman stands alone in her bedroom, turns toward the camera, gently adjusts her hair and smiles. Soft morning light through the curtains, steady camera, natural motion.",
                        placeholder="Descreva a cena e o movimento.",
                        elem_id="video-main-prompt",
                    )

                    with gr.Row():
                        translate_btn = gr.Button("🌐 Traduzir PT→EN", size="sm", scale=1)
                        expand_wc_btn = gr.Button("🎲 Expandir Wildcards", size="sm", scale=1)
                        template_dd = gr.Dropdown(
                            choices=[TEMPLATE_PLACEHOLDER, *[(k, k) for k in PROMPT_TEMPLATES.keys()]],
                            value="",
                            label="Aplicar Template",
                            show_label=False,
                            container=False,
                            scale=2,
                            min_width=160,
                        )

                    with gr.Row():
                        profile = gr.Dropdown(
                            choices=get_profile_choices(),
                            value="standard_5s",
                            label="Qualidade & Duração",
                            min_width=130,
                        )
                        camera = gr.Dropdown(
                            choices=get_camera_choices(),
                            value="free",
                            label="Movimento de Câmera",
                            min_width=140,
                        )
                        layout = gr.Dropdown(
                            ["Automático", "Horizontal", "Vertical", "Quadrado"],
                            value="Automático",
                            label="Formato",
                            min_width=115,
                        )

                    # 4. Foto Inicial & Quadro Final (I2V / Keyframe Conditioning)
                    with gr.Accordion(
                        "🖼️ Foto Inicial / Keyframes (Opcional · Imagem → Vídeo)", open=False
                    ) as media_acc:
                        with gr.Row():
                            img = gr.Image(
                                label="Foto Inicial (deixe vazio para Texto → Vídeo)",
                                type="filepath",
                                sources=["upload", "clipboard"],
                                height=165,
                            )
                            last = gr.Image(
                                label="Quadro Final (MiniMax H3 & LTX Video 2.0)",
                                type="filepath",
                                sources=["upload", "clipboard"],
                                height=165,
                                visible=False,
                            )
                        with gr.Row():
                            mode = gr.Dropdown(
                                ["Preservar com bordas desfocadas", "Recorte central"],
                                value="Preservar com bordas desfocadas",
                                label="Ajuste de Proporção da Foto",
                            )
                            cropped = gr.Image(
                                label="Prévia do Enquadramento", interactive=False, height=130
                            )

                    # 5. Prompt Final Editável & Negativo (Foco V5.4!)
                    with gr.Accordion("Prompt final e negativo", open=False):
                        with gr.Row():
                            preview_final_btn = gr.Button("🔄 Montar Prévia (Câmera + LoRAs + Cena)", size="sm")
                            preview_tr_chk = gr.Checkbox(value=True, label="Traduzir PT→EN ao montar")
                        video_token_md = gr.Markdown("")
                        use_edited_final = gr.Checkbox(
                            value=False,
                            label="Usar o texto editado sem recompor o prompt",
                        )
                        final = gr.Textbox(
                            label="Prompt Positivo Final (enviado ao motor de vídeo)",
                            lines=3,
                            interactive=True,
                            elem_id="video-final-prompt",
                        )
                        with gr.Row():
                            choose = gr.Dropdown(
                                choices=get_negative_choices(),
                                value="detailed",
                                label="Preset Negativo",
                                allow_custom_value=True,
                                scale=1,
                            )
                            neg = gr.Textbox(
                                value=ALL_NEGATIVES["detailed"],
                                label="Prompt Negativo Final (editável · ignorado no MiniMax H3)",
                                lines=2,
                                interactive=True,
                                scale=2,
                            )
                        choose.input(lambda k: ALL_NEGATIVES.get(k, k), choose, neg, queue=False)

                    with gr.Row():
                        automatic = gr.Checkbox(value=True, label="Reduzir qualidade e repetir se faltar memória", scale=3)
                        estimate = gr.Button("Verificar recursos", size="sm", scale=1)
                    prediction = gr.Markdown("")
                    with gr.Row(elem_id="video-actions"):
                        go = gr.Button("🎬 Gerar Vídeo", variant="primary", scale=4, size="lg")
                        cancel = gr.Button("⏹ Parar", scale=1, size="lg")

                    # 6. Assistente de Cena Estruturado & Wildcards
                    with gr.Accordion("🧱 Assistente de Cena & Wildcards", open=False):
                        with gr.Row():
                            character = gr.Textbox(label="👤 Sujeito / Personagem", lines=2)
                            action = gr.Textbox(label="🎬 Ação / Movimento", lines=2)
                        with gr.Row():
                            environment = gr.Textbox(label="🌍 Ambiente", lines=2)
                            tech = gr.Textbox(label="⚙️ Detalhes Técnicos", lines=2)
                        with gr.Row():
                            style_dd = gr.Dropdown(
                                choices=get_style_labels(),
                                value="Livre (sem estilo extra)",
                                label="Estilo",
                            )
                            lighting_dd = gr.Dropdown(
                                choices=get_lighting_labels(),
                                value="Livre",
                                label="Iluminação",
                            )
                            env_dd = gr.Dropdown(
                                choices=get_environment_labels(),
                                value="Livre",
                                label="Cenário",
                            )
                        with gr.Row():
                            struct_translate = gr.Checkbox(value=True, label="Traduzir blocos PT→EN")
                            struct_anatomy = gr.Checkbox(value=True, label="Reforço anatômico no negativo")
                        with gr.Row():
                            apply_structured = gr.Button("✨ Enviar para Cena Principal", variant="primary", size="sm")
                            clear_structured = gr.Button("🗑️ Limpar blocos", size="sm")
                        gr.Markdown("**Inserir Wildcard rápido na Cena:**")
                        insert_wildcard_buttons(prompt, WILDCARD_MANAGER)

                    # 7. Parâmetros Avançados, A/B e Performance
                    with gr.Accordion("Duração e ajustes avançados", open=False):
                        with gr.Row():
                            duration = gr.Slider(
                                0,
                                12,
                                value=0,
                                step=1,
                                label="Segundos (0 = usa perfil)",
                            )
                            steps = gr.Slider(
                                0,
                                80,
                                value=0,
                                step=1,
                                label="Passos (0 = usa perfil)",
                            )
                        with gr.Row():
                            cfg = gr.Slider(1.0, 12.0, value=5.0, step=0.5, label="Força CFG (Wan / LTX / Hunyuan)")
                            seed = gr.Number(
                                value=-1,
                                minimum=-1,
                                maximum=4294967295,
                                precision=0,
                                label="Seed (-1 sorteia)",
                            )
                            face_fix_chk = gr.Checkbox(value=False, label="Refinar Rostos")

                        ab = gr.Radio(
                            choices=[
                                ("Vídeo único", "single"),
                                ("Negativos A/B", "neg"),
                                ("Sem / Com LoRA", "lora"),
                            ],
                            value="single",
                            label="Comparação A/B (mesma seed)",
                        )
                        with gr.Group(visible=False) as ab_box:
                            choose2 = gr.Dropdown(
                                choices=get_negative_choices(),
                                value="cinematic",
                                label="Preset Negativo B",
                            )
                            other = gr.Textbox(value=ALL_NEGATIVES["cinematic"], label="Texto Negativo B", lines=2)
                            choose2.input(lambda k: ALL_NEGATIVES.get(k, k), choose2, other, queue=False)
                        ab.change(lambda v: gr.update(visible=v == "neg"), ab, ab_box, queue=False)

                        gr.Markdown("**Otimizações de Hardware (aplicadas na próxima carga):**")
                        with gr.Row():
                            opt_8bit = gr.Checkbox(value=ENABLE_8BIT_QUANTIZATION, label="Quantização 8-bit")
                            opt_flash = gr.Checkbox(value=ENABLE_FLASH_ATTN2, label="SDPA / Flash Attention")
                            opt_compile = gr.Checkbox(value=ENABLE_TORCH_COMPILE, label="torch.compile")
                            opt_fp16_vae = gr.Checkbox(value=FORCE_FP16_VAE, label="VAE FP16 (T4)")
                        opt_apply_btn = gr.Button("Aplicar Opções de Performance", size="sm")
                        opt_status = gr.Markdown("")
                        opt_apply_btn.click(
                            VIDEO_ENGINE.set_performance_options,
                            [opt_compile, opt_8bit, opt_flash, opt_fp16_vae],
                            opt_status,
                            queue=False,
                        )

                # ---------- COLUNA DIREITA: PLAYER & AÇÕES PÓS-GERAÇÃO ----------
                with gr.Column(scale=7, min_width=340, elem_id="video-viewer"):
                    result = gr.Video(label="Resultado · MP4", interactive=False, height=440, elem_id="video-result")
                    summary = gr.Markdown("Descreva a cena ou o movimento para habilitar a geração.")
                    msg = gr.Markdown(
                        ""
                    )

                    with gr.Row():
                        with gr.Accordion("🖼️ Extrair Quadro para Editar", open=False):
                            with gr.Row():
                                position = gr.Slider(0, 100, value=50, step=1, label="Posição no vídeo (%)", scale=3)
                                frame_btn = gr.Button("Enviar quadro para Editar", scale=2)

                    with gr.Accordion("📦 Arquivos & Relatórios da Geração (ZIP / JSON / CSV)", open=False):
                        bundle = gr.File(label="Pacote completo da geração (.ZIP)", interactive=False)
                        with gr.Row():
                            meta = gr.File(label="Configuração (.JSON)", interactive=False)
                            table = gr.File(label="Relatório acumulado (.CSV)", interactive=False)

        # ==================== SUB-ABA 2: HISTÓRICO ====================
        with gr.Tab("Histórico", id="video_history") as hist_tab:
            gr.Markdown("Baixe seus vídeos e configurações JSON antes de encerrar a sessão do Google Colab.")
            sel = gr.Dropdown([], label="Gerações desta sessão", interactive=True)

            with gr.Row():
                old = gr.Video(interactive=False, label="Vídeo salvo", height=380)
                with gr.Column():
                    saved_pos = gr.Slider(0, 100, value=50, step=1, label="Posição no vídeo (%)")
                    saved_frame_btn = gr.Button("Enviar quadro para Editar")
                    config = gr.File(
                        label="JSON · selecione no histórico ou envie arquivo",
                        file_types=[".json"],
                        interactive=True,
                    )
                    restore_btn = gr.Button("🔄 Restaurar em Criar Vídeo", variant="primary")
                    gr.Markdown("Restaura parâmetros principais. Reenvie foto inicial e LoRAs se necessário.")

            hist_tab.select(listing, outputs=sel, queue=False)
            sel.change(pick, sel, [old, config], queue=False)
            restore_btn.click(
                restore,
                config,
                [
                    model,
                    last,
                    prompt,
                    profile,
                    layout,
                    seed,
                    cfg,
                    neg,
                    camera,
                    steps,
                    duration,
                    ab,
                    img,
                    lora_dds[0],
                    lora_dds[1],
                    mode,
                    choose,
                    lora_dds[2],
                    use_edited_final,
                    final,
                ],
                queue=False,
            ).success(lambda: gr.update(selected="video_create"), outputs=_video_subtabs, queue=False)

        # ==================== SUB-ABA 3: FERRAMENTAS ====================
        tools_tab(shared, result)

        # ==================== EVENTOS CONECTADOS ====================
        translate_btn.click(translate_text_pt_en, prompt, prompt)
        expand_wc_btn.click(expand_prompt_wildcards, prompt, prompt, queue=False)

        gr.on(
            [obj.change for obj in (img, profile, layout, mode, model)],
            preview,
            [img, profile, layout, mode, model],
            cropped,
            queue=False,
        )

        # Contagem e dicas de LoRAs de vídeo
        gr.on(
            [d.change for d in lora_dds],
            _video_lora_panel_label,
            lora_dds,
            vlora_panel,
            queue=False,
            show_progress="hidden",
        )
        for l_dd, l_w, l_hint in zip(lora_dds, lora_weights, lora_hints):
            l_dd.input(on_video_lora_slot_change, l_dd, [l_w, l_hint], queue=False)

        # Editor rápido do LoRA 1
        lora_dds[0].change(
            load_quick_lora_editor,
            lora_dds[0],
            [qe_name, qe_family, qe_target, qe_group, qe_mode, qe_weight, qe_triggers, qe_status],
            queue=False,
        )
        qe_family.input(
            lambda f: gr.update(choices=get_video_target_model_choices(f), value="Todos da família"),
            qe_family,
            qe_target,
            queue=False,
        )
        qe_save_btn.click(
            save_quick_lora_editor,
            [
                lora_dds[0],
                qe_name,
                qe_family,
                qe_target,
                qe_group,
                qe_mode,
                qe_weight,
                qe_triggers,
                model,
                img,
                vlora_group_dd,
                lora_dds[1],
                lora_dds[2],
            ],
            [
                vlora_group_dd,
                lora_dds[0],
                lora_dds[1],
                lora_dds[2],
                lora_weights[0],
                lora_hints[0],
                qe_status,
            ],
            queue=False,
        )

        # Prompt estruturado & templates
        apply_structured.click(
            apply_structured_to_video,
            [
                character,
                action,
                environment,
                tech,
                style_dd,
                lighting_dd,
                env_dd,
                camera,
                neg,
                struct_anatomy,
                struct_translate,
            ],
            [prompt, neg],
        )
        clear_structured.click(
            lambda: ("", "", "", "", "Livre (sem estilo extra)", "Livre", "Livre"),
            outputs=[character, action, environment, tech, style_dd, lighting_dd, env_dd],
            queue=False,
        )
        template_dd.change(
            apply_template,
            template_dd,
            [prompt, camera, style_dd, lighting_dd, env_dd, neg, template_dd],
            queue=False,
        )

        # Montar prévia editável do Prompt Final de Vídeo
        preview_final_btn.click(
            lambda *args: (*build_video_preview_prompt(*args), True),
            [
                model,
                prompt,
                camera,
                neg,
                preview_tr_chk,
                lora_dds[0],
                lora_weights[0],
                lora_trigs[0],
                lora_dds[1],
                lora_weights[1],
                lora_trigs[1],
                lora_dds[2],
                lora_weights[2],
                lora_trigs[2],
            ],
            [final, neg, video_token_md, use_edited_final],
        )
        # Se o usuário digitar diretamente no Prompt Final, ativa automaticamente o modo editado manual
        editing = final.input(lambda: True, outputs=use_edited_final, queue=False)
        use_edited_final.change(
            lambda active: gr.update(
                label="Cena Principal (ignorada · usando Prompt Final editado)"
                if active
                else "Cena e Movimento (suporta __wildcards__ e PT→EN)"
            ),
            use_edited_final,
            prompt,
            queue=False,
        )

        # Validação em tempo real + atualização automática da prévia quando não congelada
        check_params = [
            prompt,
            ab,
            neg,
            other,
            cfg,
            camera,
            profile,
            duration,
            steps,
            model,
            use_edited_final,
            final,
            lora_dds[0],
            lora_weights[0],
            lora_trigs[0],
            lora_dds[1],
            lora_weights[1],
            lora_trigs[1],
            lora_dds[2],
            lora_weights[2],
            lora_trigs[2],
        ]
        gr.on(
            [x.change for x in check_params if x is not final],
            check,
            check_params,
            [summary, go, final],
            queue=False,
            show_progress="hidden",
        )

        editing.then(check, check_params, [summary, go, final], queue=False, show_progress="hidden")

        # Atualização de filtros (família, modalidade, grupo de LoRA, quadro final e VRAM)
        gr.on(
            [
                model.change,
                img.change,
                profile.change,
                vlora_group_dd.input,
                refresh_vloras_btn.click,
                video_tab.select,
            ],
            filters,
            [model, img, profile, vlora_group_dd, lora_dds[0], lora_dds[1], lora_dds[2]],
            [support, last, vlora_group_dd, lora_dds[0], lora_dds[1], lora_dds[2]],
            queue=False,
            show_progress="hidden",
        )

        # Cross-modal: Imagem/Edição → Vídeo
        send.click(selected_image, [selected, batch], [img, media_acc, tabs], queue=False)
        edited.click(edited_image, edit_gallery, [img, tabs], queue=False).then(
            lambda: gr.update(open=True), outputs=media_acc, queue=False)

        # Cross-modal: Vídeo → Aba Editar
        frame_btn.click(extract_frame, [result, position], [editor, tabs], queue=False)
        saved_frame_btn.click(extract_frame, [old, saved_pos], [editor, tabs], queue=False)

        # Geração, Cancelamento e Pré-Carga na GPU
        go.click(
            run,
            [
                model,
                last,
                img,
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
                lora_dds[0],
                lora_weights[0],
                lora_dds[1],
                lora_weights[1],
                lora_dds[2],
                lora_weights[2],
                lora_trigs[0],
                lora_trigs[1],
                lora_trigs[2],
                use_edited_final,
                final,
                neg,
                face_fix_chk,
                automatic,
                checkpoint,
            ],
            [result, msg, meta, table, bundle],
            show_progress_on=[result],
            **shared,
        )
        gr.on([model.input, img.change, profile.input, layout.input, duration.input], lambda: "", outputs=prediction, queue=False)
        estimate.click(forecast, [model, img, profile, layout, duration, checkpoint], prediction, queue=False)
        cancel.click(interrupt, queue=False)
        warm.click(
            preload,
            [model, img, profile, automatic, checkpoint],
            [msg, support],
            **shared,
        ).then(
            filters,
            [model, img, profile, vlora_group_dd, lora_dds[0], lora_dds[1], lora_dds[2]],
            [support, last, vlora_group_dd, lora_dds[0], lora_dds[1], lora_dds[2]],
            queue=False,
        )
        free.click(
            unload_video_gpu,
            [model, profile],
            [msg, support],
            **shared,
        ).then(
            filters,
            [model, img, profile, vlora_group_dd, lora_dds[0], lora_dds[1], lora_dds[2]],
            [support, last, vlora_group_dd, lora_dds[0], lora_dds[1], lora_dds[2]],
            queue=False,
        )

    return result


__all__ = ["build_video", "extract_frame", "edited_image", "selected_image"]
