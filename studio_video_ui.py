"""Interface completa da Aba Vídeo — geração, histórico, ferramentas, LoRA Browser, wildcards e cross-modal."""
from pathlib import Path
from typing import Any, List, Optional
import gradio as gr
import imageio.v2 as io
from PIL import Image

from studio_core import translate_text_pt_en
from studio_video_core import (
    ENABLE_8BIT_QUANTIZATION,
    ENABLE_FLASH_ATTN2,
    ENABLE_TORCH_COMPILE,
    FORCE_FP16_VAE,
    LTX,
    MODELS,
    VIDEO_ENGINE,
    WAN,
    format_vram_markdown,
    get_video_model_choices,
    release,
)
from studio_video_library import get_choices_for_model
from studio_video_models import VideoModelFamily, get_model_spec, resolve_model_key
from studio_video_pipelines import (
    build_video_structured_prompt,
    check,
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
from studio_video_search import build_lora_browser_tab
from studio_video_tools import tools_tab
from studio_wildcards import (
    WILDCARD_MANAGER,
    build_wildcard_browser,
    expand_wildcards,
    insert_wildcard_buttons,
)


# ============================================================
# FUNÇÕES AUXILIARES
# ============================================================

def preload(name: str, image: Optional[str]):
    spec = get_model_spec(name)
    VIDEO_ENGINE.load_model(name, bool(image))
    label = spec.display_name if spec else name
    return f"✅ **{label}** pré-carregado para " + ("**Imagem → Vídeo**." if image else "**Texto → Vídeo**.")


def selected_image(path: str, batch: list):
    """Envia imagem selecionada na galeria da Aba 1 para a Aba Vídeo."""
    if not path and batch:
        first = batch[0]
        path = first.get("path", "") if isinstance(first, dict) else str(first)
    if not path or not Path(path).is_file():
        raise gr.Error("Gere ou selecione uma imagem na galeria antes de enviar para Vídeo.")
    return path, gr.update(selected="video")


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
    """Envia imagem editada da Aba 2 para a Aba Vídeo."""
    if not items:
        raise gr.Error("Aplique uma edição na Aba Editar antes de animar.")
    path = _unwrap_gallery_path(items[0])
    if not path or not Path(path).is_file():
        raise gr.Error("Arquivo da edição não encontrado.")
    return path, gr.update(selected="video")


def extract_frame(video: Optional[str], percent: float):
    """Extrai um frame percentual do vídeo MP4 e abre na Aba Editar."""
    if not video:
        raise gr.Error("Selecione ou gere um vídeo primeiro.")
    with io.get_reader(video) as reader:
        total = max(reader.count_frames(), 1)
        index = min(max(round((total - 1) * float(percent) / 100.0), 0), total - 1)
        image = Image.fromarray(reader.get_data(index)).convert("RGB")
    return image, gr.update(selected="editor")


def filters(name: str, path: Optional[str], profile_key: str, first: Optional[str], second: Optional[str]):
    """Atualiza metadados do modelo, estimativa de VRAM, visibilidade do quadro final e LoRAs compatíveis."""
    key = resolve_model_key(name)
    spec = get_model_spec(key)
    mode = "Imagem" if path else "Texto"
    lora_items = get_choices_for_model(key, mode)
    valid_keys = {k for _, k in lora_items}

    def _upd(val):
        return gr.update(choices=lora_items, value=val if val in valid_keys else None)

    supported_modes = list(MODELS.get(key, {}).keys())
    parts = [" · ".join(supported_modes) if supported_modes else "Experimental"]
    if spec:
        parts.append(f"{spec.default_resolution[0]}×{spec.default_resolution[1]} @ {spec.default_fps}fps")
        if spec.family == VideoModelFamily.COGVIDEO:
            parts.append("fixo 720×480, 49 quadros (perfil ajusta apenas os passos)")
        elif spec.max_frames <= 1:
            parts.append("gerador de Keyframe (1 quadro de alta qualidade)")
        if spec.experimental:
            parts.append("experimental")
    if mode not in MODELS.get(key, {}):
        parts.append("⚠ remova a foto inicial" if path else "⚠ requer foto inicial (I2V)")

    vram_md = format_vram_markdown(key, profile_key)
    is_ltx = bool(spec and spec.family == VideoModelFamily.LTX)
    last_upd = gr.update(visible=is_ltx) if is_ltx else gr.update(visible=False, value=None)
    return " · ".join(parts), vram_md, last_upd, _upd(first), _upd(second)


def apply_template(template_name: Optional[str]):
    """Preenche prompt, câmera, assistentes e negativo a partir de um template."""
    if not template_name or template_name not in PROMPT_TEMPLATES:
        return (gr.update(),) * 6
    t = PROMPT_TEMPLATES[template_name]
    return (
        t.get("prompt", ""),
        t.get("camera", "free"),
        t.get("style", "Livre (sem estilo extra)"),
        t.get("lighting", "Livre"),
        t.get("environment", "Livre"),
        t.get("negative", ALL_NEGATIVES["detailed"]),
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
# BUILD VIDEO TAB
# ============================================================

def build_video(shared, tabs, editor, send, edited, selected, batch, edit_gallery, video_tab):
    with gr.Tabs() as video_subtabs:
        # ==================== SUB-ABA 1: CRIAR ====================
        with gr.Tab("Criar", id="video_create"):
            with gr.Row():
                with gr.Column(scale=1):
                    with gr.Group():
                        model = gr.Dropdown(
                            choices=get_video_model_choices(),
                            value=WAN,
                            label="Modelo de Vídeo / Keyframe",
                            elem_id="video-model-dd",
                        )
                        vram_info = gr.Markdown(
                            format_vram_markdown(WAN, "standard_5s"),
                            elem_id="vram-estimate",
                        )

                    support = gr.Markdown("Texto · Imagem · 832×480 @ 24fps", elem_id="model-support")

                    img = gr.Image(
                        label="Foto inicial (opcional · deixe vazio para Texto → Vídeo)",
                        type="filepath",
                        sources=["upload", "clipboard"],
                        height=175,
                    )

                    last = gr.Image(
                        label="Quadro final (opcional · exclusivo família LTX Video)",
                        type="filepath",
                        height=140,
                        visible=False,
                    )

                    prompt = gr.Textbox(
                        label="Cena e movimento (suporta __wildcards__ e PT→EN)",
                        lines=3,
                        placeholder="A small sailboat glides across a mountain lake at sunrise.",
                        elem_id="video-main-prompt",
                    )

                    with gr.Row():
                        translate_btn = gr.Button("🌐 Traduzir PT→EN", size="sm")
                        expand_wc_btn = gr.Button("🎲 Expandir Wildcards", size="sm")

                    translate_btn.click(translate_text_pt_en, prompt, prompt)
                    expand_wc_btn.click(expand_prompt_wildcards, prompt, prompt, queue=False)

                    # Prompt Estruturado (Avançado)
                    with gr.Accordion("🧱 Prompt Estruturado (Avançado)", open=False):
                        with gr.Row():
                            character = gr.Textbox(label="👤 Personagem / Sujeito", lines=2)
                            action = gr.Textbox(label="🎬 Ação / Movimento", lines=2)
                        with gr.Row():
                            environment = gr.Textbox(label="🌍 Ambiente", lines=2)
                            tech = gr.Textbox(label="⚙️ Detalhes técnicos", lines=2)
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
                        with gr.Row():
                            env_dd = gr.Dropdown(
                                choices=get_environment_labels(),
                                value="Livre",
                                label="Cenário",
                            )
                            camera_dd = gr.Dropdown(
                                choices=get_camera_choices(),
                                value="free",
                                label="Câmera do Assistente",
                            )
                        with gr.Row():
                            struct_translate = gr.Checkbox(value=True, label="Traduzir blocos PT→EN")
                            struct_anatomy = gr.Checkbox(value=True, label="Reforço anatômico no negativo")
                        with gr.Row():
                            apply_structured = gr.Button("✨ Montar no Prompt Principal", variant="primary")
                            clear_structured = gr.Button("🗑️ Limpar blocos")

                    # Templates rápidos
                    with gr.Accordion("📋 Templates Prontos", open=False):
                        template_dd = gr.Dropdown(
                            choices=list(PROMPT_TEMPLATES.keys()),
                            label="Escolher Template",
                            value=None,
                        )

                    # Parâmetros principais
                    with gr.Row():
                        profile = gr.Dropdown(
                            choices=get_profile_choices(),
                            value="standard_5s",
                            label="Perfil de Qualidade",
                        )
                        camera = gr.Dropdown(
                            choices=get_camera_choices(),
                            value="free",
                            label="Movimento de Câmera",
                        )

                    with gr.Accordion("Enquadramento e Prompt Final", open=False):
                        layout = gr.Dropdown(
                            ["Automático", "Horizontal", "Vertical", "Quadrado"],
                            value="Automático",
                            label="Formato",
                        )
                        mode = gr.Dropdown(
                            ["Preservar com bordas desfocadas", "Recorte central"],
                            value="Preservar com bordas desfocadas",
                            label="Ajuste da Foto Inicial",
                        )
                        cropped = gr.Image(interactive=False, show_label=False, height=180)
                        final = gr.Textbox(label="Prompt final enviado ao modelo", interactive=False)

                    gr.on(
                        [obj.change for obj in (img, profile, layout, mode, model)],
                        preview,
                        [img, profile, layout, mode, model],
                        cropped,
                        queue=False,
                    )

                    # Duração, passos, seed
                    with gr.Accordion("Duração, Passos e Seed", open=False):
                        duration = gr.Slider(
                            0,
                            10,
                            value=0,
                            step=1,
                            label="Segundos · 0 usa a duração do perfil",
                            info="Acima de 5s consome significativamente mais VRAM.",
                        )
                        steps = gr.Slider(0, 100, value=0, step=1, label="Passos · 0 usa os passos do perfil")
                        seed = gr.Number(
                            value=42,
                            minimum=-1,
                            maximum=4294967295,
                            precision=0,
                            label="Seed · -1 sorteia",
                        )

                    # Negativos e A/B
                    with gr.Accordion("Negativos e Comparação A/B", open=False):
                        cfg = gr.Slider(1, 12, value=5.0, step=0.5, label="Força do Prompt (CFG)")
                        choose = gr.Dropdown(
                            choices=get_negative_choices(),
                            value="detailed",
                            label="Preset Negativo A",
                            allow_custom_value=True,
                        )
                        neg = gr.Textbox(value=ALL_NEGATIVES["detailed"], label="Texto Negativo A", lines=2)
                        choose.input(lambda k: ALL_NEGATIVES.get(k, k), choose, neg, queue=False)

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

                    # LoRAs de Vídeo
                    with gr.Accordion("🔧 LoRAs de Vídeo", open=False):
                        gr.Markdown("Cadastre LoRAs na aba **Biblioteca** ou busque online no **LoRA Browser**.")
                        lora_browser_btn = gr.Button("🔍 Abrir LoRA Browser", variant="secondary", size="sm")
                        lora_slots = []
                        for i in range(1, 3):
                            with gr.Row():
                                lora_dd = gr.Dropdown(
                                    choices=get_choices_for_model(WAN, "Texto"),
                                    value=None,
                                    label=f"LoRA {i}",
                                    interactive=True,
                                )
                                lora_w = gr.Slider(0, 1.5, value=0.75, step=0.05, label=f"Peso {i}")
                            lora_slots.extend([lora_dd, lora_w])
                        gr.Markdown("⚠ LoRAs Turbo/Lightning exigem ajuste manual de passos/CFG conforme ficha do autor.")

                    # Otimizações de Performance (Vídeo)
                    with gr.Accordion("⚡ Otimizações de Performance (Experimental)", open=False):
                        with gr.Row():
                            opt_8bit = gr.Checkbox(value=ENABLE_8BIT_QUANTIZATION, label="Quantização 8-bit (bitsandbytes)")
                            opt_flash = gr.Checkbox(value=ENABLE_FLASH_ATTN2, label="SDPA / Flash Attention")
                        with gr.Row():
                            opt_compile = gr.Checkbox(value=ENABLE_TORCH_COMPILE, label="torch.compile (Inductor)")
                            opt_fp16_vae = gr.Checkbox(value=FORCE_FP16_VAE, label="Forçar VAE FP16 (T4)")
                        opt_apply_btn = gr.Button("Aplicar Opções de Performance", size="sm")
                        opt_status = gr.Markdown("")
                        opt_apply_btn.click(
                            VIDEO_ENGINE.set_performance_options,
                            [opt_compile, opt_8bit, opt_flash, opt_fp16_vae],
                            opt_status,
                            queue=False,
                        )

                    # Wildcards Browser
                    build_wildcard_browser(WILDCARD_MANAGER)

                with gr.Column(scale=1):
                    result = gr.Video(label="Resultado · MP4", interactive=False, height=360)

                    with gr.Accordion("🖼️ Extrair Frame para Edição (SDXL)", open=False):
                        position = gr.Slider(0, 100, value=50, step=1, label="Posição no vídeo (%)")
                        frame_btn = gr.Button("Enviar Frame para Aba Editar")

                    summary = gr.Markdown("Descreva a cena ou o movimento.")

                    with gr.Row():
                        go = gr.Button("🎬 Gerar Vídeo", variant="primary", scale=3, size="lg")
                        cancel = gr.Button("⏹ Parar", scale=1, size="lg")

                    msg = gr.Markdown("O primeiro uso baixa os pesos do modelo selecionado do Hugging Face.")
                    bundle = gr.File(label="📦 Baixar pacote (MP4 + JSON + CSV)", interactive=False)

                    with gr.Accordion("📊 Métricas e Memória", open=False):
                        meta = gr.File(label="Última configuração (JSON)", interactive=False)
                        table = gr.File(label="Relatório CSV acumulado", interactive=False)
                        with gr.Row():
                            warm = gr.Button("🔥 Pré-carregar Modelo")
                            free = gr.Button("🧹 Liberar Memória Vídeo")

                    insert_wildcard_buttons(prompt, WILDCARD_MANAGER)

        # ==================== SUB-ABA 2: HISTÓRICO ====================
        with gr.Tab("Histórico e Configurações", id="video_history") as hist_tab:
            gr.Markdown("A sessão do Colab é temporária. Baixe seus vídeos e JSONs antes de desconectar.")
            sel = gr.Dropdown([], label="Gerações desta sessão", interactive=True)

            with gr.Row():
                old = gr.Video(interactive=False, label="Vídeo salvo")
                with gr.Column():
                    saved_pos = gr.Slider(0, 100, value=50, step=1, label="Posição no vídeo (%)")
                    saved_frame_btn = gr.Button("Enviar Frame para Aba Editar")
                    config = gr.File(
                        label="JSON · selecione no histórico ou envie arquivo",
                        file_types=[".json"],
                        interactive=True,
                    )
                    restore_btn = gr.Button("🔄 Restaurar em Criar", variant="primary")
                    gr.Markdown("Restaura parâmetros principais. Reenvie a foto inicial e LoRAs se necessário.")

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
                    lora_slots[0],
                    lora_slots[2],
                    mode,
                    choose,
                ],
                queue=False,
            )

        # ==================== SUB-ABA 3: FERRAMENTAS ====================
        tools_tab(shared, result)

        # ==================== SUB-ABA 4: LORA BROWSER ====================
        build_lora_browser_tab()

        # ==================== EVENTOS CONECTADOS ====================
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
                camera_dd,
                neg,
                struct_anatomy,
                struct_translate,
            ],
            [prompt, neg],
        )
        clear_structured.click(
            lambda: ("", "", "", "", "Livre (sem estilo extra)", "Livre", "Livre", "free"),
            outputs=[character, action, environment, tech, style_dd, lighting_dd, env_dd, camera_dd],
            queue=False,
        )
        template_dd.change(
            apply_template,
            template_dd,
            [prompt, camera, style_dd, lighting_dd, env_dd, neg],
            queue=False,
        )
        lora_browser_btn.click(
            lambda: gr.update(selected="lora_browser"),
            outputs=video_subtabs,
            queue=False,
        )

        params = [prompt, ab, neg, other, cfg, camera, profile, duration, steps, model]
        gr.on([x.change for x in params], check, params, [summary, go, final], queue=False)

        gr.on(
            [model.change, img.change, profile.change, video_tab.select],
            filters,
            [model, img, profile, lora_slots[0], lora_slots[2]],
            [support, vram_info, last, lora_slots[0], lora_slots[2]],
            queue=False,
        )

        # Cross-modal: Imagem/Edição → Vídeo
        send.click(selected_image, [selected, batch], [img, tabs], queue=False)
        edited.click(edited_image, edit_gallery, [img, tabs], queue=False)

        # Cross-modal: Vídeo → Aba Editar
        frame_btn.click(extract_frame, [result, position], [editor, tabs], queue=False)
        saved_frame_btn.click(extract_frame, [old, saved_pos], [editor, tabs], queue=False)

        # Geração, Cancelamento e VRAM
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
                *lora_slots,
            ],
            [result, msg, meta, table, bundle],
            **shared,
        )
        cancel.click(interrupt, queue=False)
        warm.click(preload, [model, img], msg, **shared)
        free.click(release, outputs=msg, **shared)

    return result


__all__ = ["build_video", "extract_frame", "edited_image", "selected_image"]
