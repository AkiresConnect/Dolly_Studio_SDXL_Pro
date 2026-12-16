import os
import gradio as gr
from PIL import Image

from studio_core import (
    ACCEL_CHOICES,
    MODEL_CHOICES,
    RESOLUTION_CHOICES,
    SAMPLER_CHOICES,
    STOP_EVENT,
    create_batch_zip,
)
from studio_pipelines import (
    ENGINE,
    _resolve_model_id,
    run_edit_inpaint,
    run_ip_adapter_generation,
    run_multi_subject_composer,
    run_txt2img,
)


def apply_quality_preset(preset: str):
    if preset == "turbo_4":
        return "lightning_4", "euler_trailing", 4, 1.8, False
    if preset == "fast_8":
        return "lightning_8", "euler_trailing", 8, 2.0, False
    if preset == "balanced":
        return "none", "dpmpp_2m_karras", 28, 5.5, False
    return "none", "dpmpp_sde_karras", 38, 5.5, True


def stop_batch():
    STOP_EVENT.set()
    return "Solicitação de parada enviada. Encerrando após a imagem atual..."


def on_gallery_select(batch_meta, evt: gr.SelectData):
    if not batch_meta or evt.index >= len(batch_meta):
        return "", -1
    item = batch_meta[evt.index]
    return item.get("path", ""), item.get("seed", -1)


def send_selected_to_editor(path: str):
    if not path or not os.path.exists(path):
        return gr.update(), "Selecione primeiro uma imagem na galeria."
    img = Image.open(path).convert("RGB")
    return img, f"Imagem enviada para a aba 'Editar & Inpaint': {os.path.basename(path)}"


def export_zip(batch_meta):
    if not batch_meta:
        return None, "Nenhuma imagem gerada no lote atual para compactar."
    paths = [m["path"] for m in batch_meta if "path" in m]
    zpath = create_batch_zip(paths, ENGINE.output_dir)
    if not zpath:
        return None, "Arquivos do lote não encontrados."
    return zpath, f"ZIP pronto para download ({len(paths)} imagens + metadados JSON)."


def set_custom_lora(lora_source: str, weight: float):
    ENGINE.custom_lora_path = lora_source.strip() if lora_source and lora_source.strip() else None
    ENGINE.custom_lora_weight = float(weight)
    if ENGINE.pipe is not None:
        ENGINE.ensure_lora("none", ENGINE.custom_lora_path, ENGINE.custom_lora_weight)
    return ENGINE.get_status_text(), (
        f"LoRA customizado configurado: {ENGINE.custom_lora_path or 'Removido'}"
    )


def apply_civitai_token(token_str: str):
    msg = ENGINE.set_civitai_token(token_str)
    return ENGINE.get_status_text(), msg


def preload_ip_adapter(mode: str, model_key: str, custom_model: str, use_offload: bool):
    model_id = _resolve_model_id(model_key, custom_model)
    ENGINE.ensure_base_model(model_id, bool(use_offload))
    ENGINE.ensure_ip_adapter(mode, 0.65)
    return ENGINE.get_status_text(), f"IP-Adapter ({mode}) baixado e pronto."


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Studio SDXL Modular") as demo:
        gr.Markdown(
            f"## Studio SDXL Modular (Sem Censura) — `{ENGINE.gpu_name}` "
            f"| Precisão: `{str(ENGINE.dtype).replace('torch.', '')}` | Boot leve (downloads sob demanda)"
        )

        batch_state = gr.State([])
        selected_path_state = gr.State("")

        with gr.Tabs():
            # ==================== ABA 1: GERAR TEXTO -> IMAGEM ====================
            with gr.Tab("1. Gerar (Texto → Imagem)"):
                with gr.Row():
                    with gr.Column(scale=1):
                        preset_radio = gr.Radio(
                            choices=[
                                ("Rascunho Turbo (4 passos - Lightning)", "turbo_4"),
                                ("Rascunho Rápido (8 passos - Lightning)", "fast_8"),
                                ("Padrão Qualidade (28 passos)", "balanced"),
                                ("Máximo Detalhe + Face Fix (38 passos)", "quality"),
                            ],
                            value="balanced",
                            label="Perfis de Velocidade / Qualidade (1 clique)",
                        )
                        with gr.Row():
                            model_choice = gr.Dropdown(
                                choices=MODEL_CHOICES, value="juggernaut_v9", label="Modelo Base"
                            )
                            accel_mode = gr.Dropdown(
                                choices=ACCEL_CHOICES, value="none", label="Acelerador (LoRA sob demanda)"
                            )
                        custom_model = gr.Textbox(
                            label="Modelo customizado HF, URL Civitai/safetensors ou caminho local (opcional)",
                            placeholder="Ex.: autor/modelo-sdxl ou https://civitai.com/api/download/models/...",
                        )
                        prompt = gr.Textbox(
                            label="Prompt (suporta textos longos sem corte de 77 tokens)",
                            lines=4,
                            placeholder="Descreva a cena, pessoa, roupas, iluminação, câmera...",
                        )
                        negative_prompt = gr.Textbox(
                            label="Prompt Negativo",
                            lines=2,
                            value="low quality, worst quality, blurry, watermark, text, deformed, bad anatomy, extra limbs",
                        )
                        anatomy_boost = gr.Checkbox(
                            value=True,
                            label="Reforço automático de anatomia (rosto, olhos, mãos e proporções)",
                        )
                        with gr.Row():
                            res_choice = gr.Dropdown(
                                choices=RESOLUTION_CHOICES, value="sq_1024", label="Proporção / Resolução"
                            )
                            sampler_choice = gr.Dropdown(
                                choices=SAMPLER_CHOICES, value="dpmpp_2m_karras", label="Sampler"
                            )
                        with gr.Row():
                            custom_w = gr.Slider(512, 1536, value=1024, step=64, label="Largura (modo personalizado)")
                            custom_h = gr.Slider(512, 1536, value=1024, step=64, label="Altura (modo personalizado)")
                        with gr.Row():
                            steps = gr.Slider(4, 50, value=28, step=1, label="Passos (Steps)")
                            cfg = gr.Slider(1.0, 12.0, value=5.5, step=0.1, label="CFG Scale")
                        with gr.Row():
                            num_images = gr.Slider(1, 16, value=1, step=1, label="Quantidade no Lote")
                            seed = gr.Number(value=-1, precision=0, label="Seed (-1 = aleatória)")
                        with gr.Row():
                            face_fix = gr.Checkbox(
                                value=False, label="Auto-Refinamento de Rosto (ADetailer nativo)"
                            )
                            face_strength = gr.Slider(
                                0.20, 0.60, value=0.38, step=0.02, label="Força do Face Fix"
                            )
                        with gr.Row():
                            img_format = gr.Radio(["PNG", "JPEG", "WEBP"], value="PNG", label="Formato")
                            img_quality = gr.Slider(70, 100, value=95, step=1, label="Qualidade JPG/WEBP")
                        use_offload = gr.Checkbox(
                            value=False, label="Economizar VRAM (CPU Offload — ative se der OOM)"
                        )
                        with gr.Row():
                            gen_btn = gr.Button("Gerar Imagens", variant="primary")
                            stop_btn = gr.Button("Parar Lote", variant="stop")

                    with gr.Column(scale=1):
                        gallery = gr.Gallery(
                            label="Galeria em Tempo Real (clique numa imagem para selecionar)",
                            columns=2,
                            height=520,
                        )
                        with gr.Row():
                            selected_seed_box = gr.Number(
                                value=-1, precision=0, label="Seed selecionada", interactive=False
                            )
                            use_seed_btn = gr.Button("Usar esta Seed")
                            send_edit_btn = gr.Button("Enviar p/ Editar & Inpaint")
                            zip_btn = gr.Button("Gerar ZIP do Lote")
                        zip_file = gr.File(label="Download do Lote (.ZIP)")
                        status_box = gr.Textbox(label="Log de Execução", lines=5, interactive=False)

            # ==================== ABA 2: EDITAR & INPAINT ====================
            with gr.Tab("2. Editar Imagem & Inpaint"):
                gr.Markdown(
                    "Suba uma foto (pessoa, carro, ambiente ou objeto) ou clique em **Enviar p/ Editar** na Aba 1. "
                    "Use o **pincel** para pintar apenas a região que deseja alterar/adicionar no modo Inpaint."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        edit_editor = gr.ImageEditor(
                            type="pil",
                            label="Imagem Base (pinte com o pincel onde quer editar no modo Inpaint)",
                            height=460,
                        )
                        edit_mode = gr.Radio(
                            choices=[
                                ("Editar SÓ a área pintada (Inpaint)", "inpaint"),
                                ("Transformar / Refinar imagem inteira (Img2Img)", "img2img"),
                            ],
                            value="inpaint",
                            label="Modo de Edição",
                        )
                        edit_prompt = gr.Textbox(
                            label="O que gerar ou alterar",
                            lines=3,
                            placeholder="Ex.: metallic silver hatchback car parked on wet asphalt, realistic lighting...",
                        )
                        with gr.Row():
                            edit_strength = gr.Slider(
                                0.15, 0.99, value=0.72, step=0.02, label="Força da Alteração (Denoising)"
                            )
                            edit_blur = gr.Slider(
                                0, 32, value=12, step=2, label="Suavização da Borda (Mask Blur)"
                            )
                        with gr.Row():
                            edit_steps = gr.Slider(4, 50, value=28, step=1, label="Passos")
                            edit_cfg = gr.Slider(1.0, 12.0, value=5.5, step=0.1, label="CFG Scale")
                            edit_seed = gr.Number(value=-1, precision=0, label="Seed (-1)")
                        edit_face_fix = gr.Checkbox(value=False, label="Aplicar Auto-Fix de Rosto após edição")
                        edit_btn = gr.Button("Aplicar Edição", variant="primary")
                    with gr.Column(scale=1):
                        edit_gallery = gr.Gallery(label="Resultado da Edição", columns=1, height=520)
                        edit_status = gr.Textbox(label="Log de Edição", lines=5, interactive=False)

            # ==================== ABA 3: REFERENCIA VISUAL & TROCA DE ROSTO ====================
            with gr.Tab("3. Referência Visual & Troca de Rosto"):
                gr.Markdown(
                    "Baixa o **IP-Adapter ViT-H** automaticamente na primeira execução desta aba. "
                    "Você pode criar uma **nova cena** com o rosto/carro/objeto de referência, ou subir uma **foto de destino** "
                    "e pintar onde quer substituir o rosto ou inserir o elemento."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        ref_mode = gr.Radio(
                            choices=[
                                ("Rosto / Consistência de Pessoa (IP-Adapter Plus-Face)", "face"),
                                ("Carro / Objeto / Ambiente / Estilo (IP-Adapter Plus)", "plus"),
                            ],
                            value="face",
                            label="Tipo de Transferência",
                        )
                        ref_image = gr.Image(
                            type="pil", label="Imagem de Referência (Rosto, Carro, Produto ou Cena)", height=280
                        )
                        with gr.Row():
                            auto_crop = gr.Checkbox(
                                value=True, label="Recortar rosto automaticamente (recomendado p/ Face)"
                            )
                            ip_scale = gr.Slider(
                                0.15, 1.0, value=0.65, step=0.05, label="Fidelidade à Referência"
                            )
                        target_editor = gr.ImageEditor(
                            type="pil",
                            label="(Opcional) Foto de Destino — pinte o rosto/área p/ substituir nela",
                            height=320,
                        )
                        ref_prompt = gr.Textbox(
                            label="Prompt da Cena / Iluminação",
                            lines=3,
                            placeholder="Ex.: portrait photo of a man standing in a modern city street at golden hour, 85mm lens",
                        )
                        with gr.Row():
                            ref_res = gr.Dropdown(
                                choices=[c for c in RESOLUTION_CHOICES if c[1] != "custom"],
                                value="port_896",
                                label="Resolução (se Nova Cena)",
                            )
                            target_strength = gr.Slider(
                                0.30, 0.95, value=0.75, step=0.05, label="Força na Foto de Destino"
                            )
                        with gr.Row():
                            ref_steps = gr.Slider(4, 50, value=28, step=1, label="Passos")
                            ref_cfg = gr.Slider(1.0, 12.0, value=5.5, step=0.1, label="CFG Scale")
                            ref_seed = gr.Number(value=-1, precision=0, label="Seed (-1)")
                        ref_btn = gr.Button("Gerar com Referência", variant="primary")
                    with gr.Column(scale=1):
                        ref_gallery = gr.Gallery(label="Resultado", columns=1, height=540)
                        ref_status = gr.Textbox(label="Log IP-Adapter", lines=6, interactive=False)

            # ==================== ABA 4: COMPOSITOR MULTI-SUJEITO ====================
            with gr.Tab("4. Compositor Multi-Sujeito (Itens Separados)"):
                gr.Markdown(
                    "Resolve o vazamento de características entre elementos paralelos (ex.: **Pessoa detalhada + Carro detalhado**). "
                    "O motor gera uma cena base coesa e depois refina a **Zona A** e a **Zona B** com prompts isolados."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        multi_scene = gr.Textbox(
                            label="Cenário, Ambiente e Iluminação (comum aos dois)",
                            lines=2,
                            placeholder="Ex.: candid 35mm night photography on a wet downtown street, warm streetlights, realistic bokeh",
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
                            label="Sujeito A (descrição independente — ex.: Pessoa)",
                            lines=3,
                            placeholder="Ex.: 28-year-old Brazilian man wearing dark green jacket and jeans, natural posture, looking at camera",
                        )
                        multi_sub_b = gr.Textbox(
                            label="Sujeito B (descrição independente — ex.: Carro / Objeto)",
                            lines=3,
                            placeholder="Ex.: parked metallic silver hatchback car with glowing headlights, water droplets on hood",
                        )
                        with gr.Row():
                            multi_res = gr.Dropdown(
                                choices=[c for c in RESOLUTION_CHOICES if c[1] != "custom"],
                                value="land_1152",
                                label="Formato da Cena",
                            )
                            multi_strength = gr.Slider(
                                0.35, 0.78, value=0.58, step=0.02, label="Força do Refino por Zona"
                            )
                        with gr.Row():
                            multi_steps = gr.Slider(4, 50, value=26, step=1, label="Passos")
                            multi_cfg = gr.Slider(1.0, 12.0, value=5.5, step=0.1, label="CFG Scale")
                            multi_seed = gr.Number(value=-1, precision=0, label="Seed (-1)")
                        multi_face_fix = gr.Checkbox(value=True, label="Aplicar Auto-Fix de Rosto no resultado final")
                        multi_btn = gr.Button("Compor Cena Multi-Sujeito", variant="primary")
                    with gr.Column(scale=1):
                        multi_gallery = gr.Gallery(
                            label="Evolução (1. Base → 2. Zona A → 3. Final)", columns=2, height=540
                        )
                        multi_status = gr.Textbox(label="Log Multi-Sujeito", lines=5, interactive=False)

            # ==================== ABA 5: MODELOS, LORAS & SISTEMA ====================
            with gr.Tab("5. Modelos, LoRAs & Sistema"):
                sys_status = gr.Textbox(
                    label="Telemetria do Ambiente (GPU / VRAM / Modelo Ativo)",
                    value=ENGINE.get_status_text(),
                    lines=7,
                    interactive=False,
                )
                with gr.Row():
                    refresh_sys_btn = gr.Button("Atualizar Telemetria")
                    clear_vram_btn = gr.Button("Descarregar Modelos e Limpar VRAM", variant="stop")

                gr.Markdown("### Autenticação Civitai (Seguro — nunca salvo no código)")
                with gr.Row():
                    civitai_token_in = gr.Textbox(
                        label="API Key do Civitai para esta sessão (opcional se já salvou em Colab Secrets)",
                        placeholder="Cole sua chave API aqui (fica apenas na RAM desta sessão)",
                        type="password",
                    )
                    apply_token_btn = gr.Button("Aplicar Token Civitai")

                gr.Markdown("### LoRA Customizado (SDXL 1.0 / Illustrious / NoobAI / Pony)")
                with gr.Row():
                    custom_lora_in = gr.Textbox(
                        label="ID Hugging Face, URL Civitai ou caminho local .safetensors (vazio p/ remover)",
                        placeholder="Ex.: https://civitai.com/api/download/models/...",
                    )
                    custom_lora_w = gr.Slider(0.1, 1.5, value=0.8, step=0.05, label="Peso do LoRA")
                apply_lora_btn = gr.Button("Aplicar / Remover LoRA Customizado")

                gr.Markdown("### Pré-carregamento Sob Demanda & Persistência")
                with gr.Row():
                    preload_face_btn = gr.Button("Pré-baixar IP-Adapter Face")
                    preload_plus_btn = gr.Button("Pré-baixar IP-Adapter Plus (Objetos/Estilo)")
                    drive_toggle = gr.Checkbox(value=False, label="Salvar imagens automaticamente no Google Drive")
                sys_msg = gr.Textbox(label="Retorno da Operação", interactive=False)

        # ==================== EVENTOS ====================
        preset_radio.change(
            fn=apply_quality_preset,
            inputs=[preset_radio],
            outputs=[accel_mode, sampler_choice, steps, cfg, face_fix],
        )

        gen_btn.click(
            fn=run_txt2img,
            inputs=[
                model_choice, custom_model, accel_mode, sampler_choice,
                prompt, negative_prompt, anatomy_boost, res_choice, custom_w, custom_h,
                steps, cfg, num_images, seed, face_fix, face_strength,
                img_format, img_quality, use_offload,
            ],
            outputs=[gallery, status_box, batch_state],
        )
        stop_btn.click(fn=stop_batch, outputs=[status_box])

        gallery.select(
            fn=on_gallery_select,
            inputs=[batch_state],
            outputs=[selected_path_state, selected_seed_box],
        )
        use_seed_btn.click(fn=lambda s: s, inputs=[selected_seed_box], outputs=[seed])
        send_edit_btn.click(
            fn=send_selected_to_editor,
            inputs=[selected_path_state],
            outputs=[edit_editor, status_box],
        )
        zip_btn.click(fn=export_zip, inputs=[batch_state], outputs=[zip_file, status_box])

        edit_btn.click(
            fn=run_edit_inpaint,
            inputs=[
                edit_editor, edit_mode, model_choice, custom_model, accel_mode, sampler_choice,
                edit_prompt, negative_prompt, anatomy_boost, edit_strength, edit_blur,
                edit_steps, edit_cfg, edit_seed, edit_face_fix, img_format, img_quality, use_offload,
            ],
            outputs=[edit_gallery, edit_status],
        )

        ref_btn.click(
            fn=run_ip_adapter_generation,
            inputs=[
                ref_mode, ref_image, auto_crop, ip_scale, target_editor, target_strength,
                model_choice, custom_model, accel_mode, sampler_choice,
                ref_prompt, negative_prompt, anatomy_boost, ref_res,
                ref_steps, ref_cfg, ref_seed, img_format, img_quality, use_offload,
            ],
            outputs=[ref_gallery, ref_status],
        )

        multi_btn.click(
            fn=run_multi_subject_composer,
            inputs=[
                multi_scene, multi_layout, multi_sub_a, multi_sub_b, multi_strength,
                model_choice, custom_model, accel_mode, sampler_choice,
                negative_prompt, anatomy_boost, multi_res,
                multi_steps, multi_cfg, multi_seed, multi_face_fix,
                img_format, img_quality, use_offload,
            ],
            outputs=[multi_gallery, multi_status],
        )

        refresh_sys_btn.click(fn=ENGINE.get_status_text, outputs=[sys_status])
        clear_vram_btn.click(
            fn=lambda: (ENGINE.unload_all(), ENGINE.get_status_text()),
            outputs=[sys_msg, sys_status],
        )
        apply_token_btn.click(
            fn=apply_civitai_token,
            inputs=[civitai_token_in],
            outputs=[sys_status, sys_msg],
        )
        apply_lora_btn.click(
            fn=set_custom_lora,
            inputs=[custom_lora_in, custom_lora_w],
            outputs=[sys_status, sys_msg],
        )
        preload_face_btn.click(
            fn=lambda m, c, o: preload_ip_adapter("face", m, c, o),
            inputs=[model_choice, custom_model, use_offload],
            outputs=[sys_status, sys_msg],
        )
        preload_plus_btn.click(
            fn=lambda m, c, o: preload_ip_adapter("plus", m, c, o),
            inputs=[model_choice, custom_model, use_offload],
            outputs=[sys_status, sys_msg],
        )
        drive_toggle.change(
            fn=lambda en: (ENGINE.set_drive_mode(en), ENGINE.get_status_text()),
            inputs=[drive_toggle],
            outputs=[sys_msg, sys_status],
        )

    return demo


def launch_app():
    demo = build_ui()
    demo.queue(default_concurrency_limit=1).launch(
        share=True, inline=False, debug=True, show_error=True
    )
