import os
import gradio as gr
from PIL import Image

from studio_core import (
    ACCEL_CHOICES,
    QUALITY_PROFILE_CHOICES,
    RESOLUTION_CHOICES,
    SAMPLER_CHOICES,
    STOP_EVENT,
    clear_disk_cache,
    clear_ui_logs,
    create_batch_zip,
    get_recent_logs,
)
from studio_library import CHECKPOINT_FAMILIES, LIBRARY, LORA_FAMILY_CHOICES
from studio_pipelines import (
    ENGINE,
    build_preview_prompt,
    run_edit_inpaint,
    run_ip_adapter_generation,
    run_multi_subject_composer,
    run_txt2img,
)
from studio_presets import (
    CAMERA_PRESETS,
    ENVIRONMENT_PRESETS,
    LIGHTING_PRESETS,
    STYLE_PRESETS,
    build_tech_string_from_assistants,
)


def sync_profile_to_advanced(profile: str):
    if profile == "turbo_4":
        return "lightning_4", "euler_trailing", 4, 1.8, False
    if profile == "fast_8":
        return "lightning_8", "euler_trailing", 8, 2.0, False
    if profile == "balanced":
        return "none", "dpmpp_2m_karras", 28, 5.5, False
    if profile == "quality":
        return "none", "dpmpp_sde_karras", 38, 5.5, True
    return gr.update(), gr.update(), gr.update(), gr.update(), gr.update()


def on_model_or_lora_change(ckpt_id: str, lora_id: str):
    compat_md = LIBRARY.get_compatibility_markdown(ckpt_id, lora_id)
    lr = LIBRARY.get_lora(lora_id)
    if not lr:
        return 0.85, "*Nenhum LoRA ativo.*", compat_md
    trig = lr["trigger_words"] or "Sem trigger words cadastradas."
    base_txt = f" | Treinado em: `{lr['base_hint']}`" if lr.get("base_hint") else ""
    return lr["default_weight"], f"**Triggers do LoRA:** `{trig}`{base_txt}", compat_md


def on_ckpt_change_only(ckpt_id: str, lora_id: str):
    return LIBRARY.get_compatibility_markdown(ckpt_id, lora_id)


def on_positive_preset_select(preset_name: str):
    return LIBRARY.positive_presets.get(preset_name, "")


def apply_scene_assistants(style_k: str, cam_k: str, light_k: str, env_k: str, cur_env: str):
    tech_str = build_tech_string_from_assistants(style_k, cam_k, light_k)
    env_preset = ENVIRONMENT_PRESETS.get(env_k, "")
    new_env = env_preset if env_preset else cur_env
    return new_env, tech_str


def stop_batch():
    STOP_EVENT.set()
    return "Parada solicitada! Interrompendo passo atual...", get_recent_logs()


def on_gallery_select(batch_meta, evt: gr.SelectData):
    if not batch_meta or evt.index >= len(batch_meta):
        return "", -1
    item = batch_meta[evt.index]
    return item.get("path", ""), item.get("seed", -1)


def send_selected_to_editor(path: str):
    if not path or not os.path.exists(path):
        return gr.update(), "Selecione primeiro uma imagem na galeria."
    img = Image.open(path).convert("RGB")
    return img, f"Imagem enviada para a Aba 2 (Editar & Inpaint): {os.path.basename(path)}"


def export_zip(batch_meta):
    if not batch_meta:
        return None, "Nenhuma imagem gerada no lote atual para compactar."
    paths = [m["path"] for m in batch_meta if "path" in m]
    zpath = create_batch_zip(paths, ENGINE.output_dir)
    if not zpath:
        return None, "Arquivos do lote não encontrados."
    return zpath, f"ZIP pronto para download ({len(paths)} imagens + metadados JSON)."


def _library_refresh_outputs(select_ckpt=None, select_lora=None, select_pos_preset=None):
    ckpt_choices = LIBRARY.get_checkpoint_choices()
    rem_ckpt_choices = LIBRARY.get_removable_checkpoint_choices()
    lora_choices = LIBRARY.get_lora_choices()
    rem_lora_choices = LIBRARY.get_removable_lora_choices()
    pos_names = LIBRARY.get_positive_preset_names()

    ckpt_upd = gr.update(choices=ckpt_choices, value=select_ckpt) if select_ckpt else gr.update(choices=ckpt_choices)
    rem_ckpt_upd = gr.update(choices=rem_ckpt_choices, value=rem_ckpt_choices[0][1] if rem_ckpt_choices else None)
    lora_upd = gr.update(choices=lora_choices, value=select_lora) if select_lora else gr.update(choices=lora_choices)
    rem_lora_upd = gr.update(choices=rem_lora_choices, value=rem_lora_choices[0][1] if rem_lora_choices else None)
    pos_upd = (
        gr.update(choices=pos_names, value=select_pos_preset)
        if select_pos_preset
        else gr.update(choices=pos_names)
    )
    backup_upd = gr.update(value=LIBRARY.export_backup_zip())
    return ckpt_upd, rem_ckpt_upd, lora_upd, rem_lora_upd, pos_upd, backup_upd, LIBRARY.get_summary_markdown()


def handle_add_checkpoint(name, source, family, validate_now, cur_lora_id):
    try:
        new_id, msg = LIBRARY.add_checkpoint(
            name=name,
            source=source,
            family=family,
            validate_now=bool(validate_now),
            civitai_token=ENGINE.civitai_token,
            civitai_red_token=ENGINE.civitai_red_token,
        )
        compat = LIBRARY.get_compatibility_markdown(new_id, cur_lora_id)
        return (*_library_refresh_outputs(select_ckpt=new_id), compat, "", "", msg)
    except Exception as exc:
        return (
            gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
            LIBRARY.get_summary_markdown(), gr.update(), name, source, f"ERRO: {exc}",
        )


def handle_add_lora(name, source, weight, triggers, family_override, validate_now, cur_ckpt_id):
    try:
        new_id, msg = LIBRARY.add_lora(
            name=name,
            source=source,
            default_weight=float(weight),
            trigger_words=triggers,
            family_override=family_override,
            validate_now=bool(validate_now),
            civitai_token=ENGINE.civitai_token,
            civitai_red_token=ENGINE.civitai_red_token,
        )
        lr = LIBRARY.get_lora(new_id)
        trig_hint = f"**Triggers do LoRA:** `{lr['trigger_words'] or 'Nenhuma'}`" if lr else "*Nenhum LoRA ativo.*"
        compat = LIBRARY.get_compatibility_markdown(cur_ckpt_id, new_id)
        return (*_library_refresh_outputs(select_lora=new_id), float(weight), trig_hint, compat, "", "", "", msg)
    except Exception as exc:
        return (
            gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
            LIBRARY.get_summary_markdown(), gr.update(), gr.update(), gr.update(),
            name, source, triggers, f"ERRO: {exc}",
        )


def handle_reclassify_loras(cur_ckpt_id, cur_lora_id):
    msg = LIBRARY.reclassify_saved_loras(
        civitai_token=ENGINE.civitai_token,
        civitai_red_token=ENGINE.civitai_red_token,
    )
    compat = LIBRARY.get_compatibility_markdown(cur_ckpt_id, cur_lora_id)
    return (*_library_refresh_outputs(select_ckpt=cur_ckpt_id, select_lora=cur_lora_id), compat, msg)


def handle_remove_checkpoint(ckpt_id, cur_lora_id):
    msg = LIBRARY.remove_checkpoint(ckpt_id)
    compat = LIBRARY.get_compatibility_markdown("juggernaut_v9", cur_lora_id)
    return (*_library_refresh_outputs(select_ckpt="juggernaut_v9"), compat, msg)


def handle_remove_lora(lora_id, cur_ckpt_id):
    msg = LIBRARY.remove_lora(lora_id)
    compat = LIBRARY.get_compatibility_markdown(cur_ckpt_id, "none")
    return (*_library_refresh_outputs(select_lora="none"), 0.85, "*Nenhum LoRA ativo.*", compat, msg)


def handle_save_positive_preset(preset_name, preset_text):
    try:
        msg = LIBRARY.save_positive_preset(preset_name, preset_text)
        return (*_library_refresh_outputs(select_pos_preset=preset_name.strip()), "", msg)
    except Exception as exc:
        return (
            gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
            LIBRARY.get_summary_markdown(), preset_name, f"ERRO: {exc}",
        )


def handle_import_library(file_obj):
    if file_obj is None:
        return (
            gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
            LIBRARY.get_summary_markdown(), gr.update(), "Selecione um arquivo .zip ou .json.",
        )
    try:
        fpath = file_obj.name if hasattr(file_obj, "name") else str(file_obj)
        msg = LIBRARY.import_backup_file(fpath)
        compat = LIBRARY.get_compatibility_markdown("juggernaut_v9", "none")
        return (*_library_refresh_outputs(select_ckpt="juggernaut_v9", select_lora="none"), compat, msg)
    except Exception as exc:
        return (
            gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
            LIBRARY.get_summary_markdown(), gr.update(), f"ERRO: {exc}",
        )


def apply_civitai_tokens(token_com: str, token_red: str):
    msgs = []
    if token_com is not None:
        msgs.append(ENGINE.set_civitai_token(token_com))
    if token_red is not None:
        msgs.append(ENGINE.set_civitai_red_token(token_red))
    return ENGINE.get_status_text(), " | ".join(msgs), get_recent_logs()


def preload_ip_adapter(mode: str, ckpt_id: str, use_offload: bool, use_vae_fp16_fix: bool):
    ckpt = LIBRARY.get_checkpoint(ckpt_id)
    ENGINE.ensure_base_model(ckpt["source"], bool(use_offload), use_vae_fp16_fix=bool(use_vae_fp16_fix))
    ENGINE.ensure_ip_adapter(mode, 0.65)
    return ENGINE.get_status_text(), f"IP-Adapter ({mode}) baixado e pronto.", get_recent_logs()


def build_ui() -> gr.Blocks:
    default_pos_name = LIBRARY.get_positive_preset_names()[0]
    default_pos_text = LIBRARY.positive_presets.get(default_pos_name, "")
    initial_compat = LIBRARY.get_compatibility_markdown("juggernaut_v9", "none")
    initial_backup_zip = LIBRARY.export_backup_zip()
    offload_label = (
        "Economizar VRAM (CPU Offload — ligado automaticamente p/ T4 / ≤16GB)"
        if ENGINE.recommended_offload
        else "Economizar VRAM (CPU Offload — opcional na L4 / 24GB)"
    )

    with gr.Blocks(title="Dolly Studio SDXL Pro v3.2") as demo:
        gr.Markdown(
            f"## Dolly Studio SDXL Pro v3.2 — `{ENGINE.gpu_name}` ({ENGINE.vram_gb:.1f} GB) "
            f"| Precisão: `{str(ENGINE.dtype).replace('torch.', '')}` | Prompts até 600 tokens"
        )

        batch_state = gr.State([])
        selected_path_state = gr.State("")

        with gr.Tabs():
            # ==================== ABA 1: CRIAR ====================
            with gr.Tab("1. Criar"):
                with gr.Row():
                    ckpt_dd = gr.Dropdown(
                        choices=LIBRARY.get_checkpoint_choices(),
                        value="juggernaut_v9",
                        label="Modelo Base (Biblioteca)",
                        scale=4,
                    )
                    lora_dd = gr.Dropdown(
                        choices=LIBRARY.get_lora_choices(),
                        value="none",
                        label="LoRA Ativo (Biblioteca)",
                        scale=4,
                    )
                    lora_weight_slider = gr.Slider(
                        0.1, 1.5, value=0.85, step=0.05, label="Peso LoRA", scale=2, min_width=180
                    )
                with gr.Row():
                    quality_profile = gr.Dropdown(
                        choices=QUALITY_PROFILE_CHOICES,
                        value="balanced",
                        label="Qualidade / Velocidade",
                        scale=3,
                    )
                    res_choice = gr.Dropdown(
                        choices=RESOLUTION_CHOICES,
                        value="sq_1024",
                        label="Formato",
                        scale=3,
                    )
                    num_images = gr.Slider(1, 16, value=1, step=1, label="Quantidade no Lote", scale=2, min_width=180)

                compat_banner_md = gr.Markdown(initial_compat)

                with gr.Row():
                    # Coluna esquerda: Caixas estruturadas + Prompt Final Editavel
                    with gr.Column(scale=5):
                        with gr.Row():
                            character_prompt = gr.Textbox(
                                label="1. Personagem / Sujeito",
                                lines=3,
                                placeholder="Ex.: jovem mulher de cabelo vermelho, jaqueta jeans, expressão natural...",
                                scale=4,
                            )
                            with gr.Column(scale=1, min_width=145):
                                gen_btn = gr.Button("Gerar Imagens", variant="primary", size="lg")
                                stop_btn = gr.Button("Parar Agora", variant="stop")

                        with gr.Row():
                            scene_action_prompt = gr.Textbox(
                                label="2. Ação / Cena (o que está acontecendo)",
                                lines=2,
                                placeholder="Ex.: com os braços cruzados, encostada em um carro prata, olhando para a câmera...",
                            )
                            environment_prompt = gr.Textbox(
                                label="3. Cenário / Ambiente",
                                lines=2,
                                placeholder="Ex.: rua urbana à noite com asfalto molhado, luzes de lojas ao fundo...",
                            )

                        with gr.Row():
                            pos_preset_dd = gr.Dropdown(
                                choices=LIBRARY.get_positive_preset_names(),
                                value=default_pos_name,
                                label="Preset de Prompts Positivos (Técnicos)",
                                scale=2,
                            )
                            translate_pt = gr.Checkbox(
                                value=True, label="Traduzir PT → EN", scale=1
                            )
                            auto_triggers = gr.Checkbox(
                                value=True, label="Usar Triggers do LoRA", scale=1
                            )

                        positive_tech_prompt = gr.Textbox(
                            label="4. Prompts Positivos / Técnicos (Lente, Iluminação, Ângulo, Estilo)",
                            lines=2,
                            value=default_pos_text,
                            placeholder="Ex.: candid 35mm photography, 50mm lens f/2.0, golden hour lighting...",
                        )
                        lora_hint_md = gr.Markdown("*Nenhum LoRA ativo.*")

                        with gr.Accordion("Prompt Final (Prévia e Edição Direta — remova ou altere o que quiser)", open=False):
                            with gr.Row():
                                preview_prompt_btn = gr.Button("Montar / Traduzir Prévia Agora")
                                use_edited_final = gr.Checkbox(
                                    value=False,
                                    label="Usar Prompt Final Editado abaixo (ignora montagem automática)",
                                )
                            token_info_md = gr.Markdown("*Clique em 'Montar Prévia' ou gere para ver a contagem de tokens.*")
                            edited_pos_prompt = gr.Textbox(
                                label="Prompt Positivo Final (editável)",
                                lines=3,
                                interactive=True,
                            )
                            edited_neg_prompt = gr.Textbox(
                                label="Prompt Negativo Final (editável)",
                                lines=2,
                                interactive=True,
                            )

                        with gr.Accordion("Assistente Rápido de Estilo, Lente, Iluminação e Cenário (Opcional)", open=False):
                            with gr.Row():
                                style_assist = gr.Dropdown(
                                    choices=list(STYLE_PRESETS.keys()),
                                    value="Livre (sem estilo extra)",
                                    label="Estilo",
                                )
                                camera_assist = gr.Dropdown(
                                    choices=list(CAMERA_PRESETS.keys()),
                                    value="Livre",
                                    label="Lente / Ângulo",
                                )
                            with gr.Row():
                                lighting_assist = gr.Dropdown(
                                    choices=list(LIGHTING_PRESETS.keys()),
                                    value="Livre",
                                    label="Iluminação",
                                )
                                env_assist = gr.Dropdown(
                                    choices=list(ENVIRONMENT_PRESETS.keys()),
                                    value="Livre",
                                    label="Cenário Pronto",
                                )
                            with gr.Row():
                                apply_assist_btn = gr.Button("Preencher Caixas 3 e 4 com Seleções")
                                clear_tech_btn = gr.Button("Limpar Caixa 4")

                    # Coluna direita: Galeria + Status + Logs em Tempo Real
                    with gr.Column(scale=5):
                        gallery = gr.Gallery(
                            label="Galeria em Tempo Real (clique numa imagem para selecionar)",
                            columns=2,
                            height=460,
                        )
                        with gr.Row():
                            selected_seed_box = gr.Number(
                                value=-1, precision=0, label="Seed selecionada", interactive=False
                            )
                            use_seed_btn = gr.Button("Fixar Seed")
                            send_edit_btn = gr.Button("Enviar p/ Editar")
                            zip_btn = gr.Button("Baixar Lote .ZIP")
                        zip_file = gr.File(label="Download do Lote (.ZIP)", visible=True)
                        status_box = gr.Textbox(label="Status da Geração", lines=2, interactive=False)
                        live_log_box = gr.Textbox(
                            label="Log em Tempo Real (Downloads, LoRA/PEFT, Tradução, Tokens e Avisos)",
                            value=get_recent_logs(),
                            lines=6,
                            interactive=False,
                        )
                        with gr.Row():
                            refresh_log_btn = gr.Button("Atualizar Log", size="sm")
                            clear_log_btn = gr.Button("Limpar Log", size="sm")

            # ==================== ABA 2: EDITAR & INPAINT ====================
            with gr.Tab("2. Editar & Inpaint"):
                gr.Markdown(
                    "Usa automaticamente o **Modelo Base** e o **LoRA** selecionados na Aba 1. "
                    "Pinte com o pincel onde quer editar ou adicionar um item no modo Inpaint."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        edit_editor = gr.ImageEditor(
                            type="pil",
                            label="Imagem Base (pinte onde quer modificar no modo Inpaint)",
                            height=440,
                        )
                        edit_mode = gr.Radio(
                            choices=[
                                ("Editar SÓ a área pintada (Inpaint)", "inpaint"),
                                ("Transformar / Refinar imagem inteira (Img2Img)", "img2img"),
                            ],
                            value="inpaint",
                            label="Modo",
                        )
                        edit_prompt = gr.Textbox(
                            label="O que gerar ou alterar (PT ou EN)",
                            lines=3,
                            placeholder="Ex.: carro esportivo prata estacionado no asfalto molhado, luz realista...",
                        )
                        with gr.Row():
                            edit_strength = gr.Slider(0.15, 0.99, value=0.72, step=0.02, label="Força da Alteração")
                            edit_blur = gr.Slider(0, 32, value=12, step=2, label="Suavização Borda")
                        with gr.Row():
                            edit_translate = gr.Checkbox(value=True, label="Traduzir PT → EN")
                            edit_face_fix = gr.Checkbox(value=False, label="Auto-Fix de Rosto após edição")
                        edit_btn = gr.Button("Aplicar Edição", variant="primary")
                    with gr.Column(scale=1):
                        edit_gallery = gr.Gallery(label="Resultado", columns=1, height=520)
                        edit_status = gr.Textbox(label="Log de Edição", lines=4, interactive=False)

            # ==================== ABA 3: REFERÊNCIA VISUAL & TROCA DE ROSTO ====================
            with gr.Tab("3. Referência & Rosto"):
                gr.Markdown(
                    "Usa o **Modelo Base** da Aba 1 + **IP-Adapter ViT-H** (baixado sob demanda). "
                    "Deixe a Foto de Destino vazia para criar cena nova, ou suba uma foto e pinte o rosto/área para substituir."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        ref_mode = gr.Radio(
                            choices=[
                                ("Rosto / Consistência de Pessoa (Plus-Face)", "face"),
                                ("Carro / Objeto / Ambiente / Estilo (Plus)", "plus"),
                            ],
                            value="face",
                            label="Tipo de Referência",
                        )
                        ref_image = gr.Image(type="pil", label="Imagem de Referência", height=260)
                        with gr.Row():
                            auto_crop = gr.Checkbox(value=True, label="Recortar rosto automaticamente")
                            ip_scale = gr.Slider(0.15, 1.0, value=0.65, step=0.05, label="Fidelidade")
                        target_editor = gr.ImageEditor(
                            type="pil",
                            label="(Opcional) Foto de Destino — pinte a região p/ substituir",
                            height=300,
                        )
                        ref_prompt = gr.Textbox(
                            label="Descrição da Cena / Iluminação (PT ou EN)",
                            lines=3,
                            placeholder="Ex.: retrato de um homem na rua à tarde, luz dourada, lente 85mm...",
                        )
                        with gr.Row():
                            ref_res = gr.Dropdown(
                                choices=[c for c in RESOLUTION_CHOICES if c[1] != "custom"],
                                value="port_896",
                                label="Formato (Nova Cena)",
                            )
                            target_strength = gr.Slider(0.30, 0.95, value=0.75, step=0.05, label="Força no Destino")
                            ref_translate = gr.Checkbox(value=True, label="Traduzir PT → EN")
                        ref_btn = gr.Button("Gerar com Referência", variant="primary")
                    with gr.Column(scale=1):
                        ref_gallery = gr.Gallery(label="Resultado", columns=1, height=540)
                        ref_status = gr.Textbox(label="Log IP-Adapter", lines=5, interactive=False)

            # ==================== ABA 4: COMPOSITOR MULTI-SUJEITO ====================
            with gr.Tab("4. Multi-Sujeito"):
                gr.Markdown(
                    "Separa dois elementos paralelos (ex.: **Pessoa detalhada + Carro detalhado**) em zonas isoladas "
                    "para evitar vazamento de características entre os sujeitos."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        multi_scene = gr.Textbox(
                            label="Cenário, Ambiente e Iluminação (comum aos dois)",
                            lines=2,
                            placeholder="Ex.: rua molhada à noite, luzes de postes, fotografia 35mm...",
                        )
                        multi_layout = gr.Radio(
                            choices=[
                                ("Lado a Lado (A: Esquerda | B: Direita)", "left_right"),
                                ("Primeiro Plano + Fundo (A: Centro | B: Fundo)", "center_bg"),
                                ("Superior + Inferior (A: Cima | B: Baixo)", "top_bottom"),
                            ],
                            value="left_right",
                            label="Divisão Espacial",
                        )
                        multi_sub_a = gr.Textbox(
                            label="Sujeito A (ex.: Pessoa)",
                            lines=3,
                            placeholder="Ex.: homem de 28 anos com jaqueta verde escura e calça jeans...",
                        )
                        multi_sub_b = gr.Textbox(
                            label="Sujeito B (ex.: Carro / Objeto)",
                            lines=3,
                            placeholder="Ex.: carro hatchback prata estacionado com faróis acesos...",
                        )
                        with gr.Row():
                            multi_res = gr.Dropdown(
                                choices=[c for c in RESOLUTION_CHOICES if c[1] != "custom"],
                                value="land_1152",
                                label="Formato",
                            )
                            multi_strength = gr.Slider(0.35, 0.78, value=0.58, step=0.02, label="Força Refino Zona")
                        with gr.Row():
                            multi_translate = gr.Checkbox(value=True, label="Traduzir PT → EN")
                            multi_face_fix = gr.Checkbox(value=True, label="Auto-Fix de Rosto")
                        multi_btn = gr.Button("Compor Cena Multi-Sujeito", variant="primary")
                    with gr.Column(scale=1):
                        multi_gallery = gr.Gallery(
                            label="Evolução (1. Base → 2. Zona A → 3. Final)", columns=2, height=540
                        )
                        multi_status = gr.Textbox(label="Log Multi-Sujeito", lines=4, interactive=False)

            # ==================== ABA 5: BIBLIOTECA (MODELOS, LORAS & COMPATIBILIDADE) ====================
            with gr.Tab("5. Biblioteca (Modelos & LoRAs)"):
                gr.Markdown(
                    "Cadastre seus links do **Civitai (.com ou .red)**, **Hugging Face** ou arquivos locais uma única vez. "
                    "A matriz à direita mostra a família de cada LoRA e com quais Checkpoints ele combina melhor."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### + Salvar Checkpoint Base (6 GB)")
                        new_ckpt_name = gr.Textbox(label="Apelido", placeholder="Ex.: Pony Diffusion V6 XL / WAI Illustrious")
                        new_ckpt_src = gr.Textbox(
                            label="URL Civitai (.com/.red), HF ou caminho .safetensors",
                            placeholder="https://civitai.com/api/download/models/...",
                        )
                        with gr.Row():
                            new_ckpt_family = gr.Dropdown(
                                choices=CHECKPOINT_FAMILIES, value="SDXL 1.0", label="Família"
                            )
                            new_ckpt_validate = gr.Checkbox(
                                value=False, label="Baixar e validar agora (senão baixa ao gerar)"
                            )
                        add_ckpt_btn = gr.Button("Salvar Checkpoint na Biblioteca", variant="primary")

                        gr.Markdown("---")
                        gr.Markdown("### + Salvar LoRA (20 MB – 600 MB)")
                        new_lora_name = gr.Textbox(label="Apelido do LoRA", placeholder="Ex.: Teen Titans / Estilo Pixar")
                        new_lora_src = gr.Textbox(
                            label="URL Civitai (.com/.red), HF ou caminho .safetensors",
                            placeholder="https://civitai.com/api/download/models/...",
                        )
                        with gr.Row():
                            new_lora_w = gr.Slider(0.1, 1.5, value=0.85, step=0.05, label="Peso Padrão")
                            new_lora_family = gr.Dropdown(
                                choices=LORA_FAMILY_CHOICES,
                                value="Auto (detectar do arquivo)",
                                label="Família do LoRA",
                            )
                        new_lora_validate = gr.Checkbox(
                            value=True, label="Baixar, detectar família e extrair Trigger Words agora"
                        )
                        new_lora_triggers = gr.Textbox(
                            label="Trigger Words (opcional — deixe vazio em LoRAs com vários personagens)",
                            placeholder="Ex.: raventt, purple cape",
                        )
                        add_lora_btn = gr.Button("Salvar LoRA na Biblioteca", variant="primary")

                    with gr.Column(scale=1):
                        lib_summary = gr.Markdown(LIBRARY.get_summary_markdown())
                        reclassify_btn = gr.Button("Detectar / Re-classificar Família dos LoRAs Salvos")
                        lib_status = gr.Textbox(label="Retorno da Biblioteca", lines=3, interactive=False)

                        gr.Markdown("### Remover da Biblioteca")
                        with gr.Row():
                            rem_ckpt_dd = gr.Dropdown(
                                choices=LIBRARY.get_removable_checkpoint_choices(),
                                label="Checkpoint customizado",
                            )
                            rem_ckpt_btn = gr.Button("Remover Checkpoint")
                        with gr.Row():
                            rem_lora_dd = gr.Dropdown(
                                choices=LIBRARY.get_removable_lora_choices(),
                                label="LoRA salvo",
                            )
                            rem_lora_btn = gr.Button("Remover LoRA")

                        gr.Markdown("### + Salvar Preset de Prompt Positivo (Caixa 4)")
                        with gr.Row():
                            new_pos_name = gr.Textbox(label="Nome do Preset", placeholder="Ex.: Minha Config Foto Rua")
                            save_pos_btn = gr.Button("Salvar Caixa 4 Atual como Preset")

                        gr.Markdown("### Backup Portátil (Download Direto em 1 Clique)")
                        with gr.Row():
                            export_lib_btn = gr.DownloadButton(
                                label="Baixar Backup da Biblioteca (.ZIP)",
                                value=initial_backup_zip,
                                variant="primary",
                            )
                            import_lib_file = gr.File(
                                label="Importar Backup (.ZIP ou .JSON)",
                                file_types=[".zip", ".json"],
                            )

            # ==================== ABA 6: AJUSTES AVANÇADOS & SISTEMA ====================
            with gr.Tab("6. Ajustes Avançados & Sistema"):
                gr.Markdown(
                    "Controles técnicos de inferência, chaves de API (.com e .red) e manutenção. "
                    "Para usar Steps/CFG/Sampler manuais na Aba 1, selecione **Manual (usar Aba 6)** em Qualidade."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### Parâmetros de Renderização")
                        with gr.Row():
                            manual_accel = gr.Dropdown(
                                choices=ACCEL_CHOICES, value="none", label="Acelerador (modo Manual / Abas 2-4)"
                            )
                            manual_sampler = gr.Dropdown(
                                choices=SAMPLER_CHOICES, value="dpmpp_2m_karras", label="Sampler"
                            )
                        with gr.Row():
                            manual_steps = gr.Slider(4, 50, value=28, step=1, label="Passos (Steps)")
                            manual_cfg = gr.Slider(1.0, 12.0, value=5.5, step=0.1, label="CFG Scale")
                            seed_in = gr.Number(value=-1, precision=0, label="Seed (-1 = aleatória)")
                        negative_base = gr.Textbox(
                            label="Prompt Negativo Base",
                            lines=2,
                            value="low quality, worst quality, blurry, watermark, text, deformed, bad anatomy, extra limbs",
                        )
                        with gr.Row():
                            anatomy_boost = gr.Checkbox(value=True, label="Reforço automático de anatomia")
                            use_family_tags = gr.Checkbox(
                                value=True, label="Auto-tags da Família (Pony / Illustrious / NoobAI)"
                            )
                        with gr.Row():
                            custom_w = gr.Slider(512, 1536, value=1024, step=64, label="Largura (Formato Personalizado)")
                            custom_h = gr.Slider(512, 1536, value=1024, step=64, label="Altura (Formato Personalizado)")
                        with gr.Row():
                            manual_face_fix = gr.Checkbox(value=False, label="Auto-Fix de Rosto (modo Manual)")
                            face_strength = gr.Slider(0.20, 0.60, value=0.38, step=0.02, label="Força do Face Fix")
                        with gr.Row():
                            img_format = gr.Radio(["PNG", "JPEG", "WEBP"], value="PNG", label="Formato de Saída")
                            img_quality = gr.Slider(70, 100, value=95, step=1, label="Qualidade JPG/WEBP")
                        with gr.Row():
                            use_offload = gr.Checkbox(
                                value=ENGINE.recommended_offload,
                                label=offload_label,
                            )
                            use_vae_fp16_fix = gr.Checkbox(
                                value=False,
                                label="Usar VAE FP16-Fix na T4 (decode mais rápido; desmarcado preserva VAE nativo)",
                            )

                    with gr.Column(scale=1):
                        gr.Markdown("### Telemetria, Segurança e Manutenção")
                        sys_status = gr.Textbox(
                            label="Telemetria (GPU / VRAM / VAE / PEFT / Disco / Tokens)",
                            value=ENGINE.get_status_text(),
                            lines=9,
                            interactive=False,
                        )
                        with gr.Row():
                            refresh_sys_btn = gr.Button("Atualizar Telemetria")
                            clear_vram_btn = gr.Button("Limpar VRAM", variant="stop")
                            clear_disk_btn = gr.Button("Limpar Cache Disco")

                        gr.Markdown("### Autenticação Civitai (.com e .red — roteamento automático por domínio)")
                        with gr.Row():
                            civitai_token_in = gr.Textbox(
                                label="API Key civitai.com (Secret: CIVITAI_TOKEN)",
                                placeholder="Cole a chave .com (fica apenas na RAM)",
                                type="password",
                            )
                            civitai_red_token_in = gr.Textbox(
                                label="API Key civitai.red (Secret: CIVITAI_RED_TOKEN)",
                                placeholder="Cole a chave .red (fica apenas na RAM)",
                                type="password",
                            )
                        apply_token_btn = gr.Button("Aplicar Chaves Civitai (.com / .red)")

                        gr.Markdown("### Pré-carregamento & Google Drive")
                        with gr.Row():
                            preload_face_btn = gr.Button("Pré-baixar IP-Adapter Face")
                            preload_plus_btn = gr.Button("Pré-baixar IP-Adapter Plus")
                        drive_toggle = gr.Checkbox(value=False, label="Salvar imagens automaticamente no Google Drive")
                        sys_msg = gr.Textbox(label="Retorno do Sistema", interactive=False)

        # ==================== EVENTOS ====================
        quality_profile.change(
            fn=sync_profile_to_advanced,
            inputs=[quality_profile],
            outputs=[manual_accel, manual_sampler, manual_steps, manual_cfg, manual_face_fix],
        )
        ckpt_dd.change(
            fn=on_ckpt_change_only,
            inputs=[ckpt_dd, lora_dd],
            outputs=[compat_banner_md],
        )
        lora_dd.change(
            fn=on_model_or_lora_change,
            inputs=[ckpt_dd, lora_dd],
            outputs=[lora_weight_slider, lora_hint_md, compat_banner_md],
        )
        pos_preset_dd.change(
            fn=on_positive_preset_select,
            inputs=[pos_preset_dd],
            outputs=[positive_tech_prompt],
        )
        apply_assist_btn.click(
            fn=apply_scene_assistants,
            inputs=[style_assist, camera_assist, lighting_assist, env_assist, environment_prompt],
            outputs=[environment_prompt, positive_tech_prompt],
        )
        clear_tech_btn.click(fn=lambda: "", outputs=[positive_tech_prompt])

        preview_prompt_btn.click(
            fn=build_preview_prompt,
            inputs=[
                ckpt_dd, lora_dd, character_prompt, scene_action_prompt,
                environment_prompt, positive_tech_prompt, translate_pt, auto_triggers,
                style_assist, negative_base, anatomy_boost, use_family_tags,
            ],
            outputs=[edited_pos_prompt, edited_neg_prompt, token_info_md, live_log_box],
        )

        gen_btn.click(
            fn=run_txt2img,
            inputs=[
                ckpt_dd, lora_dd, lora_weight_slider, quality_profile, res_choice, num_images,
                character_prompt, scene_action_prompt, environment_prompt, positive_tech_prompt,
                translate_pt, auto_triggers, style_assist,
                use_edited_final, edited_pos_prompt, edited_neg_prompt,
                manual_accel, manual_sampler, manual_steps, manual_cfg, seed_in,
                negative_base, anatomy_boost, use_family_tags, custom_w, custom_h,
                manual_face_fix, face_strength, img_format, img_quality, use_offload, use_vae_fp16_fix,
            ],
            outputs=[
                gallery, status_box, batch_state,
                edited_pos_prompt, edited_neg_prompt, token_info_md, live_log_box,
            ],
        )
        stop_btn.click(fn=stop_batch, outputs=[status_box, live_log_box])
        refresh_log_btn.click(fn=get_recent_logs, outputs=[live_log_box])
        clear_log_btn.click(fn=clear_ui_logs, outputs=[live_log_box])

        gallery.select(
            fn=on_gallery_select,
            inputs=[batch_state],
            outputs=[selected_path_state, selected_seed_box],
        )
        use_seed_btn.click(fn=lambda s: s, inputs=[selected_seed_box], outputs=[seed_in])
        send_edit_btn.click(
            fn=send_selected_to_editor,
            inputs=[selected_path_state],
            outputs=[edit_editor, status_box],
        )
        zip_btn.click(fn=export_zip, inputs=[batch_state], outputs=[zip_file, status_box])

        edit_btn.click(
            fn=run_edit_inpaint,
            inputs=[
                edit_editor, edit_mode, ckpt_dd, lora_dd, lora_weight_slider,
                edit_prompt, edit_translate, edit_strength, edit_blur, edit_face_fix,
                manual_accel, manual_sampler, manual_steps, manual_cfg, seed_in,
                negative_base, anatomy_boost, img_format, img_quality, use_offload, use_vae_fp16_fix,
            ],
            outputs=[edit_gallery, edit_status],
        )

        ref_btn.click(
            fn=run_ip_adapter_generation,
            inputs=[
                ref_mode, ref_image, auto_crop, ip_scale, target_editor, target_strength,
                ckpt_dd, lora_dd, lora_weight_slider, ref_prompt, ref_translate, ref_res,
                manual_accel, manual_sampler, manual_steps, manual_cfg, seed_in,
                negative_base, anatomy_boost, img_format, img_quality, use_offload, use_vae_fp16_fix,
            ],
            outputs=[ref_gallery, ref_status],
        )

        multi_btn.click(
            fn=run_multi_subject_composer,
            inputs=[
                multi_scene, multi_layout, multi_sub_a, multi_sub_b, multi_strength,
                multi_res, multi_face_fix, multi_translate, ckpt_dd, lora_dd, lora_weight_slider,
                manual_accel, manual_sampler, manual_steps, manual_cfg, seed_in,
                negative_base, anatomy_boost, img_format, img_quality, use_offload, use_vae_fp16_fix,
            ],
            outputs=[multi_gallery, multi_status],
        )

        # Eventos da Aba 5 (Biblioteca)
        lib_common_out = [
            ckpt_dd, rem_ckpt_dd, lora_dd, rem_lora_dd, pos_preset_dd, export_lib_btn, lib_summary
        ]
        add_ckpt_btn.click(
            fn=handle_add_checkpoint,
            inputs=[new_ckpt_name, new_ckpt_src, new_ckpt_family, new_ckpt_validate, lora_dd],
            outputs=lib_common_out + [compat_banner_md, new_ckpt_name, new_ckpt_src, lib_status],
        )
        add_lora_btn.click(
            fn=handle_add_lora,
            inputs=[
                new_lora_name, new_lora_src, new_lora_w, new_lora_triggers,
                new_lora_family, new_lora_validate, ckpt_dd,
            ],
            outputs=lib_common_out + [
                lora_weight_slider, lora_hint_md, compat_banner_md,
                new_lora_name, new_lora_src, new_lora_triggers, lib_status,
            ],
        )
        reclassify_btn.click(
            fn=handle_reclassify_loras,
            inputs=[ckpt_dd, lora_dd],
            outputs=lib_common_out + [compat_banner_md, lib_status],
        )
        rem_ckpt_btn.click(
            fn=handle_remove_checkpoint,
            inputs=[rem_ckpt_dd, lora_dd],
            outputs=lib_common_out + [compat_banner_md, lib_status],
        )
        rem_lora_btn.click(
            fn=handle_remove_lora,
            inputs=[rem_lora_dd, ckpt_dd],
            outputs=lib_common_out + [lora_weight_slider, lora_hint_md, compat_banner_md, lib_status],
        )
        save_pos_btn.click(
            fn=handle_save_positive_preset,
            inputs=[new_pos_name, positive_tech_prompt],
            outputs=lib_common_out + [new_pos_name, lib_status],
        )
        import_lib_file.change(
            fn=handle_import_library,
            inputs=[import_lib_file],
            outputs=lib_common_out + [compat_banner_md, lib_status],
        )

        # Eventos da Aba 6 (Sistema)
        refresh_sys_btn.click(fn=ENGINE.get_status_text, outputs=[sys_status])
        clear_vram_btn.click(
            fn=lambda: (ENGINE.unload_all(), ENGINE.get_status_text(), get_recent_logs()),
            outputs=[sys_msg, sys_status, live_log_box],
        )
        clear_disk_btn.click(
            fn=lambda: (clear_disk_cache(), ENGINE.get_status_text(), get_recent_logs()),
            outputs=[sys_msg, sys_status, live_log_box],
        )
        apply_token_btn.click(
            fn=apply_civitai_tokens,
            inputs=[civitai_token_in, civitai_red_token_in],
            outputs=[sys_status, sys_msg, live_log_box],
        )
        preload_face_btn.click(
            fn=lambda c, o, v: preload_ip_adapter("face", c, o, v),
            inputs=[ckpt_dd, use_offload, use_vae_fp16_fix],
            outputs=[sys_status, sys_msg, live_log_box],
        )
        preload_plus_btn.click(
            fn=lambda c, o, v: preload_ip_adapter("plus", c, o, v),
            inputs=[ckpt_dd, use_offload, use_vae_fp16_fix],
            outputs=[sys_status, sys_msg, live_log_box],
        )
        drive_toggle.change(
            fn=lambda en: (ENGINE.set_drive_mode(en), ENGINE.get_status_text(), get_recent_logs()),
            inputs=[drive_toggle],
            outputs=[sys_msg, sys_status, live_log_box],
        )

    return demo


def launch_app():
    demo = build_ui()
    demo.queue(default_concurrency_limit=1).launch(
        share=True, inline=False, debug=True, show_error=True
    )
