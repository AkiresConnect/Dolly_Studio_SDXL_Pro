"""Interface completa da Aba Vídeo — geração, histórico, ferramentas, LoRA browser, cross-modal."""
from pathlib import Path
from typing import Optional
import gradio as gr
import imageio.v2 as io
from PIL import Image

from studio_video_tools import tools_tab
from studio_core import translate_text_pt_en
from studio_video_core import (
    VIDEO_ENGINE, MODELS, WAN, LTX, release, clean, resolve,
    get_video_model_choices, get_video_model_choices_filtered,
    estimate_vram_usage, ENABLE_TORCH_COMPILE, ENABLE_8BIT_QUANTIZATION, ENABLE_FLASH_ATTN2,
)
from studio_video_library import choices, get_choices_for_model
from studio_video_presets import (
    profiles, presets, basic, cameras, STYLE_PRESETS, LIGHTING_PRESETS, ENVIRONMENT_PRESETS,
    ALL_PROFILES, ALL_CAMERAS, ALL_NEGATIVES, PROMPT_TEMPLATES,
    get_profile_labels, get_camera_labels, get_negative_labels,
    get_style_labels, get_lighting_labels, get_environment_labels,
)
from studio_video_pipelines import (
    preview, check, run, interrupt, listing, pick, restore,
    build_video_structured_prompt, estimate_video_prompt_tokens,
)
from studio_video_search import build_lora_browser_tab
from studio_wildcards import WILDCARD_MANAGER, expand_wildcards, build_wildcard_browser, insert_wildcard_buttons


# ============================================================
# FUNÇÕES AUXILIARES
# ============================================================

def preload(name: str, image: bool):
    VIDEO_ENGINE.load_model(name, bool(image))
    return f"{name} pronto para " + ("imagem." if image else "texto.")


def selected_image(path: str, batch: list):
    """Envia imagem da galeria de imagem para vídeo."""
    if not path and batch:
        path = batch[0]["path"]
    if not path or not Path(path).is_file():
        raise gr.Error("Gere ou selecione uma imagem antes.")
    return path, gr.update(selected="video")


def edited_image(items: list):
    """Envia imagem editada para vídeo."""
    if not items:
        raise gr.Error("Aplique uma edição antes.")
    return items[0][0], gr.update(selected="video")


def extract_frame(video: str, percent: float):
    """Extrai frame do vídeo para editor."""
    if not video:
        raise gr.Error("Selecione ou gere um vídeo.")
    with io.get_reader(video) as reader:
        index = round((reader.count_frames() - 1) * percent / 100)
        image = Image.fromarray(reader.get_data(index)).convert("RGB")
    return image, gr.update(selected="editor")


def filters(name: str, path: str, first: str, second: str):
    """Atualiza UI baseada no modelo selecionado."""
    mode = "Imagem" if path else "Texto"
    items = choices(name, mode)
    
    def update(value):
        return gr.update(choices=items, value=value if value in items else None)
    
    info = " · ".join(MODELS[name])
    if name.startswith("Cog"):
        info += " · fixo 720×480, 49 quadros a 8 fps. O perfil define só os passos."
    if name != WAN:
        info += " · experimental"
    if mode not in MODELS[name]:
        info += " · remova a foto para este modelo"
    
    return info, update(first), update(second)


def apply_template(template_name: str):
    """Aplica template de prompt pronto."""
    t = PROMPT_TEMPLATES.get(template_name, {})
    return (
        t.get("prompt", ""),
        t.get("camera", "Livre"),
        t.get("style", "Livre (sem estilo extra)"),
        t.get("lighting", "Livre"),
        t.get("environment", "Livre"),
        t.get("negative", ""),
    )


def expand_prompt_wildcards(prompt: str):
    """Expande wildcards no prompt."""
    return expand_wildcards(prompt, WILDCARD_MANAGER)


def toggle_advanced_prompt(use_advanced: bool):
    """Mostra/oculta prompt estruturado."""
    return gr.update(visible=use_advanced), gr.update(visible=not use_advanced)


def update_prompt_from_structured(
    use_advanced: bool, character: str, action: str, environment: str, tech: str,
    style: str, lighting: str, env_preset: str, camera: str,
    negative_base: str, anatomy_boost: bool, use_family_tags: bool,
    translate_pt: bool, lora_triggers: str
):
    """Atualiza prompt principal a partir do estruturado."""
    if not use_advanced:
        return gr.update(), gr.update()
    
    pos, neg = build_video_structured_prompt(
        character, action, environment, tech, style, lighting, env_preset, camera,
        negative_base, anatomy_boost, use_family_tags, translate_pt == "auto", lora_triggers
    )
    return pos, neg


def on_model_change(model_key: str, img_path: Optional[str]):
    """Atualiza estimativa de VRAM e LoRAs disponíveis."""
    spec_obj = get_video_model_choices_filtered()
    vram_est = estimate_vram_usage(model_key, "Teste · 5 s")
    lora_choices = get_choices_for_model(model_key, "Imagem" if img_path else "Texto")
    lora_dd_update = gr.update(choices=lora_choices, value=None)
    return vram_est, lora_dd_update


# ============================================================
| BUILD VIDEO TAB
# ============================================================

def build_video(shared, tabs, editor, send, edited, selected, batch, edit_gallery, video_tab):
    with gr.Tabs():
        # ==================== ABA CRIAR ====================
        with gr.Tab("Criar"):
            with gr.Row():
                with gr.Column(scale=1):
                    # Modelo e entrada
                    with gr.Group():
                        model = gr.Dropdown(
                            choices=get_video_model_choices(),
                            value="wan22_ti2v_5b",
                            label="Modelo de Vídeo",
                            elem_id="video-model-dd",
                        )
                        vram_info = gr.Markdown("VRAM estimada: —", elem_id="vram-estimate")
                        model.change(
                            lambda m, p: on_model_change(m, p),
                            [model, gr.State(None)],  # img_path será passado via change
                            [vram_info, gr.State()],  # placeholder
                            queue=False
                        )
                    
                    support = gr.Markdown("Texto · Imagem", elem_id="model-support")
                    
                    img = gr.Image(
                        label="Foto inicial (opcional · deixe vazio para Texto→Vídeo)",
                        type="filepath",
                        sources=["upload", "clipboard"],
                        height=175,
                    )
                    
                    last = gr.Image(
                        label="Quadro final (opcional · só LTX)",
                        type="filepath",
                        height=140,
                        visible=False,
                    )
                    model.change(
                        lambda n: gr.update(visible=n == LTX, value=None),
                        model, last, queue=False
                    )
                    
                    # Prompt principal
                    prompt = gr.Textbox(
                        label="Cena e movimento (prefira inglês)",
                        lines=3,
                        placeholder="A small sailboat glides across a mountain lake at sunrise.",
                        elem_id="video-main-prompt",
                    )
                    
                    with gr.Row():
                        translate_btn = gr.Button("🌐 Traduzir PT→EN", size="sm")
                        expand_wc_btn = gr.Button("🎲 Expandir Wildcards", size="sm")
                    
                    translate_btn.click(translate_text_pt_en, prompt, prompt)
                    expand_wc_btn.click(expand_prompt_wildcards, prompt, prompt)
                    
                    # Prompt Estruturado (Avançado)
                    with gr.Accordion("🧱 Prompt Estruturado (Avançado)", open=False) as adv_prompt_acc:
                        use_advanced = gr.Checkbox(label="Usar prompt estruturado", value=False)
                        
                        with gr.Row():
                            character = gr.Textbox(label="👤 Personagem", lines=2, placeholder="Descrição do personagem...")
                            action = gr.Textbox(label="🎬 Ação", lines=2, placeholder="O que está acontecendo...")
                        
                        with gr.Row():
                            environment = gr.Textbox(label="🌍 Ambiente", lines=2, placeholder="Cenário, local...")
                            tech = gr.Textbox(label="⚙️ Detalhes técnicos", lines=2, placeholder="Câmera, lente, iluminação, estilo...")
                        
                        with gr.Row():
                            style_dd = gr.Dropdown(choices=get_style_labels(), value="Livre (sem estilo extra)", label="Estilo")
                            lighting_dd = gr.Dropdown(choices=get_lighting_labels(), value="Livre", label="Iluminação")
                        
                        with gr.Row():
                            env_dd = gr.Dropdown(choices=get_environment_labels(), value="Livre", label="Cenário")
                            camera_dd = gr.Dropdown(choices=get_camera_labels(), value="Livre", label="Câmera")
                        
                        with gr.Row():
                            apply_structured = gr.Button("✨ Aplicar ao Prompt Principal", variant="primary")
                            clear_structured = gr.Button("🗑️ Limpar")
                        
                        # Conectar
                        use_advanced.change(
                            toggle_advanced_prompt, use_advanced,
                            [adv_prompt_acc, gr.State()]  # placeholder
                        )
                        
                        apply_structured.click(
                            update_prompt_from_structured,
                            [use_advanced, character, action, environment, tech,
                             style_dd, lighting_dd, env_dd, camera_dd,
                             gr.State(), gr.State(), gr.State(),  # negative_base, anatomy_boost, use_family_tags
                             gr.State(), gr.State()],  # translate_pt, lora_triggers
                            [prompt, gr.State()]  # prompt, neg placeholder
                        )
                        
                        clear_structured.click(
                            lambda: ("", "", "", "", "Livre (sem estilo extra)", "Livre", "Livre", "Livre"),
                            outputs=[character, action, environment, tech, style_dd, lighting_dd, env_dd, camera_dd]
                        )
                    
                    # Templates rápidos
                    with gr.Accordion("📋 Templates Prontos", open=False):
                        template_dd = gr.Dropdown(
                            choices=list(PROMPT_TEMPLATES.keys()),
                            label="Template",
                            value=None,
                            allow_custom_value=False,
                        )
                        template_dd.change(
                            apply_template,
                            template_dd,
                            [prompt, camera_dd, style_dd, lighting_dd, env_dd, gr.State()]
                        )
                    
                    # Parâmetros principais
                    with gr.Row():
                        profile = gr.Dropdown(
                            choices=get_profile_labels(),
                            value="Teste · 5 s",
                            label="Perfil",
                        )
                        camera = gr.Dropdown(
                            choices=get_camera_labels(),
                            value="Livre",
                            label="Câmera via prompt",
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
                            label="Ajuste",
                        )
                        cropped = gr.Image(interactive=False, show_label=False, height=180)
                        final = gr.Textbox(label="Prompt final enviado ao modelo", interactive=False)
                    
                    gr.on(
                        [obj.change for obj in (img, profile, layout, mode, model)],
                        preview, [img, profile, layout, mode, model], cropped, queue=False
                    )
                    
                    # Duração, passos, seed
                    with gr.Accordion("Duração, Passos e Seed", open=False):
                        duration = gr.Slider(0, 10, 0, step=1, label="Segundos · 0 usa o perfil",
                                           info="Acima de 5s é experimental e pode esgotar VRAM.")
                        steps = gr.Slider(0, 100, 0, step=1, label="Passos · 0 usa o perfil")
                        seed = gr.Number(value=42, minimum=-1, maximum=4294967295, precision=0,
                                       label="Seed · -1 sorteia")
                    
                    # Negativos e A/B
                    with gr.Accordion("Negativos e Comparação A/B", open=False):
                        cfg = gr.Slider(1, 12, 5, step=0.5, label="Força do Prompt (CFG)")
                        choose = gr.Dropdown(
                            choices=get_negative_labels(),
                            value="Detalhado",
                            label="Negativo A",
                            allow_custom_value=True,
                        )
                        neg = gr.Textbox(value=ALL_NEGATIVES["Detalhado"], label="Texto A")
                        choose.input(lambda k: ALL_NEGATIVES.get(k, k), choose, neg, queue=False)
                        
                        ab = gr.Radio(
                            choices=[("Vídeo único", "single"), ("Negativos A/B", "neg"), ("Sem/Com LoRA", "lora")],
                            value="single",
                            label="Comparação A/B (mesma seed)",
                        )
                        with gr.Group(visible=False) as ab_box:
                            choose2 = gr.Dropdown(
                                choices=get_negative_labels(),
                                value="Cinemático",
                                label="Negativo B",
                            )
                            other = gr.Textbox(value=ALL_NEGATIVES["Cinemático"], label="Texto B")
                            choose2.input(lambda k: ALL_NEGATIVES.get(k, k), choose2, other, queue=False)
                        ab.change(
                            lambda v: gr.update(visible=v == "neg"),
                            ab, ab_box, queue=False
                        )
                    
                    # LoRAs
                    with gr.Accordion("🔧 LoRAs de Vídeo", open=False):
                        gr.Markdown("Cadastre LoRAs na aba **Biblioteca** ou use o **LoRA Browser**.")
                        with gr.Row():
                            lora_browser_btn = gr.Button("🔍 Abrir LoRA Browser", variant="secondary")
                        lora_slots = []
                        for i in range(1, 3):
                            with gr.Row():
                                lora_dd = gr.Dropdown(
                                    choices=get_choices_for_model("wan22_ti2v_5b", "Texto"),
                                    value=None,
                                    label=f"LoRA {i}",
                                    interactive=True,
                                )
                                lora_w = gr.Slider(0, 1.5, 0.75, step=0.05, label=f"Peso {i}")
                            lora_slots.extend([lora_dd, lora_w])
                        
                        gr.Markdown("⚠ LoRAs Turbo não alteram passos/CFG automaticamente. Ajuste conforme a ficha do arquivo.")
                    
                    # Wildcards Browser
                    build_wildcard_browser(WILDCARD_MANAGER)
                
                with gr.Column(scale=1):
                    # Resultado
                    result = gr.Video(label="Resultado · MP4", interactive=False, height=360)
                    
                    # Extrair frame
                    with gr.Accordion("🖼️ Extrair Frame para Edição", open=False):
                        position = gr.Slider(0, 100, 50, step=1, label="Posição no vídeo (%)")
                        frame_btn = gr.Button("Enviar Frame para Editor")
                    
                    # Status
                    summary = gr.Markdown("Descreva a cena ou o movimento.")
                    
                    with gr.Row():
                        go = gr.Button("🎬 Gerar Vídeo", variant="primary", scale=3, size="lg")
                        cancel = gr.Button("⏹ Parar", scale=1, size="lg")
                    
                    msg = gr.Markdown("O primeiro uso baixa o modelo. Acompanhe a carga no Colab.")
                    bundle = gr.File(label="📦 Baixar pacote (vídeos + JSON + CSV)", interactive=False)
                    
                    # Métricas
                    with gr.Accordion("📊 Métricas e Memória", open=False):
                        meta = gr.File(label="Última configuração (JSON)", interactive=False)
                        table = gr.File(label="CSV acumulado", interactive=False)
                        with gr.Row():
                            warm = gr.Button("🔥 Pré-carregar Modelo")
                            free = gr.Button("🧹 Liberar Memória")
                    
                    # Wildcard buttons para prompt
                    insert_wildcard_buttons(prompt, WILDCARD_MANAGER)
        
        # ==================== ABA HISTÓRICO ====================
        with gr.Tab("Histórico e Configurações") as hist_tab:
            gr.Markdown("A sessão é temporária e compartilhada. Baixe seus arquivos antes de encerrar.")
            sel = gr.Dropdown([], label="Gerações desta sessão", interactive=True)
            
            with gr.Row():
                old = gr.Video(interactive=False, label="Vídeo salvo")
                with gr.Column():
                    saved_pos = gr.Slider(0, 100, 50, step=1, label="Posição no vídeo (%)")
                    saved_frame_btn = gr.Button("Enviar Frame para Editor")
                    config = gr.File(label="JSON · selecione no histórico ou envie arquivo", file_types=[".json"], interactive=True)
                    restore_btn = gr.Button("🔄 Restaurar em Criar", variant="primary")
                    gr.Markdown("Restaura uma variante por vez. Reenvie a foto e os LoRAs se necessários.")
            
            hist_tab.select(listing, outputs=sel, queue=False)
            sel.change(pick, sel, [old, config], queue=False)
            saved_frame_btn.click(extract_frame, [old, saved_pos], [editor, tabs])
            restore_btn.click(restore, config, [
                model, last, prompt, profile, layout, seed, cfg, neg, camera, steps, duration, ab,
                img, lora_slots[0], lora_slots[2], mode, choose
            ], queue=False)
        
        # ==================== ABA FERRAMENTAS ====================
        tools_tab(shared, result)
        
        # ==================== ABA LORA BROWSER ====================
        build_lora_browser_tab()
        
        # ==================== EVENTOS PRINCIPAIS ====================
        # Atualizar prompt final
        params = [prompt, ab, neg, other, cfg, camera, profile, duration, steps, model]
        gr.on([x.change for x in params], check, params, [summary, go, final], queue=False)
        
        # Filtros de LoRA por modelo
        def on_model_img_change(model_key, img_path, lora1, lora2):
            return filters(model_key, img_path, lora1, lora2)
        
        gr.on(
            [model.change, img.change, video_tab.select],
            on_model_img_change,
            [model, img, lora_slots[0], lora_slots[2]],
            [support, lora_slots[0], lora_slots[2]],
            queue=False
        )
        
        # Cross-modal: Imagem → Vídeo
        send.click(selected_image, [selected, batch], [img, tabs], queue=False)
        edited.click(edited_image, edit_gallery, [img, tabs], queue=False)
        
        # Extrair frames
        frame_btn.click(extract_frame, [result, position], [editor, tabs])
        saved_frame_btn.click(extract_frame, [old, saved_pos], [editor, tabs])
        
        # Geração
        go.click(run, [
            model, last, img, prompt, profile, layout, seed, cfg, neg, mode, camera, steps, ab, other,
            duration, *lora_slots
        ], [result, msg, meta, table, bundle], **shared)
        
        cancel.click(interrupt, queue=False)
        warm.click(preload, [model, img], msg, **shared)
        free.click(release, outputs=msg, **shared)
    
    return result


# ============================================================
# EXPORTS
# ============================================================

__all__ = ["build_video"]