"""Interface Gradio principal — 7 Abas: Criar, Editar, Referência, Composição, Biblioteca, Sistema, Vídeo."""
import os
from functools import partial
from html import escape
from studio_download import DOWNLOADS
from studio_core import cached_checkpoint, download_checkpoint, PERSIST_WEIGHTS, ENGINE
import gradio as gr
from PIL import Image

from studio_core import (
    ACCEL_CHOICES, QUALITY_PROFILE_CHOICES, RESOLUTION_CHOICES, SAMPLER_CHOICES,
    stop_job, clear_disk_cache, clear_ui_logs, create_batch_zip, get_recent_logs,
    estimate_prompt_tokens, translate_text_pt_en,
)
from studio_library import CHECKPOINT_FAMILIES, LIBRARY, LORA_FAMILY_CHOICES
from studio_pipelines import (
    ENGINE as PIPE_ENGINE, preload_creation, resolve_mix, profile_summary,
    token_summary, build_preview_prompt, run_edit_inpaint, run_ip_adapter_generation,
    run_multi_subject_composer, run_txt2img,
)
from studio_presets import (
    CAMERA_PRESETS, ENVIRONMENT_PRESETS, LIGHTING_PRESETS, STYLE_PRESETS,
    build_tech_string_from_assistants,
)
from studio_storage import RECIPE_FIELDS, MIX_DEFAULTS
from studio_video_ui import build_video
from studio_video_library import library_panel, choices as video_choices

GPU_QUEUE = {"concurrency_id": "studio_engine", "concurrency_limit": 1}


# ============================================================
# HELPERS UI
# ============================================================

def mix_label(*ids):
    count = sum(bool(lid and lid != "none") for lid in ids)
    return gr.update(label=f"LoRAs simultâneos · {count}/4")


def transfer_display():
    snapshot = DOWNLOADS.snapshot()
    rows = []
    for ckpt in list(LIBRARY.checkpoints):
        src = ckpt["source"]
        state, detail, elapsed = snapshot.get(src, ("", "", 0))
        if not state or state == "Disponível":
            if PIPE_ENGINE.pipe is not None and PIPE_ENGINE.model_id == src:
                state = "No motor"
            elif state == "Disponível" and DOWNLOADS.busy():
                pass
            elif cached_checkpoint(src):
                state = "Em disco"
            else:
                state, detail, elapsed = "Não baixado", "", 0
        if elapsed:
            detail = f"{detail} · {elapsed//60:02d}:{elapsed%60:02d}"
        rows.append(f'<div><b>{escape(ckpt["name"].split(" (")[0])}</b><span>{escape(state)}</span>'
                    f'<small>{escape(detail)}</small></div>')
    return '<div class="transfer-list">' + ''.join(rows) + '</div>'


def transfer_tick():
    running = DOWNLOADS.busy()
    return transfer_display(), gr.update(active=running)


def transfer_action(ids, cancel=False):
    if not ids: raise gr.Error("Selecione pelo menos um checkpoint.")
    for key in ids:
        item = LIBRARY.get_checkpoint(key)
        src = item["source"]
        if cancel: DOWNLOADS.cancel(src)
        else: DOWNLOADS.enqueue(src, item["name"], partial(download_checkpoint, src, ENGINE.civitai_token, ENGINE.civitai_red_token))
    return transfer_tick()


def transfer_panel(tab, prefix):
    target = "Google Drive" if PERSIST_WEIGHTS else "disco do Colab"
    gr.Markdown(f"### Downloads de checkpoints · {target}")
    with gr.Row():
        selection = gr.Dropdown(LIBRARY.get_checkpoint_choices(), value=[], multiselect=True, label="Checkpoints",
                                elem_id=f"{prefix}-pick", scale=5, min_width=220)
        enqueue = gr.Button("Baixar em segundo plano", variant="primary", min_width=178, elem_id=f"{prefix}-download")
        stop = gr.Button("Cancelar seleção", min_width=138)
        refresh = gr.Button("Atualizar", min_width=90)
    listing = gr.HTML(elem_id=f"{prefix}-status")
    timer = gr.Timer(1.5, active=False)
    def refresh_choices(ids):
        options = LIBRARY.get_checkpoint_choices()
        valid = {k for _, k in options}
        return gr.update(choices=options, value=[k for k in (ids or []) if k in valid]), *transfer_tick()
    def reset_choices():
        return gr.update(choices=LIBRARY.get_checkpoint_choices(), value=[]), *transfer_tick()
    options = dict(queue=False, show_progress="hidden")
    outputs = [listing, timer]
    tab.select(fn=reset_choices, outputs=[selection, *outputs], **options)
    refresh.click(fn=refresh_choices, inputs=selection, outputs=[selection, *outputs], **options)
    enqueue.click(fn=transfer_action, inputs=selection, outputs=outputs, **options)
    stop.click(fn=lambda ids: transfer_action(ids, True), inputs=selection, outputs=outputs, **options)
    timer.tick(fn=transfer_tick, outputs=outputs, **options)
    return reset_choices, [selection, *outputs]


def recipe_choices():
    return gr.update(choices=sorted(LIBRARY.recipes), value=None)


def store_creation(name, *values):
    name = (name or "").strip()
    try:
        LIBRARY.get_checkpoint(values[0])
        if not any(v and v != "none" for v in values[len(RECIPE_FIELDS)::3]):
            values = values[:len(RECIPE_FIELDS)]
        resolve_mix(values[1], values[len(RECIPE_FIELDS):])
        LIBRARY.save_recipe(name, values)
        return (gr.update(choices=sorted(LIBRARY.recipes), value=name),
                f"Salvo em {name}. {LIBRARY.sync_status}",
                gr.update(value=LIBRARY.export_backup_zip()), LIBRARY.summary_html())
    except Exception as exc:
        return gr.update(), f"Falha ao salvar. {exc}", gr.update(), gr.update()


def restore_creation(name):
    try:
        r = LIBRARY.recipes[name]
        LIBRARY.get_checkpoint(r["ckpt_id"])
        _, hint, compat = on_model_or_lora_change(r["ckpt_id"], r["lora_id"])
        extras = [r.get(k, d) for k, d in MIX_DEFAULTS.items()]
        resolve_mix(r["lora_id"], extras)
        return (*[r[k] for k in RECIPE_FIELDS], *extras, name, hint, compat,
                f"Carregado {name}. Seed -1 sorteia novo lote.", gr.update(value=None))
    except (KeyError, ValueError) as exc:
        raise gr.Error(f"Confira a configuração e modelos disponíveis. {exc}")


def count_edited(ckpt_id, pos, neg):
    ckpt = LIBRARY.get_checkpoint(ckpt_id)
    pipe = PIPE_ENGINE.pipe if PIPE_ENGINE.model_id == ckpt["source"] else None
    return token_summary(estimate_prompt_tokens(pipe, pos, neg))


def on_model_or_lora_change(ckpt_id: str, lora_id: str):
    compat_md = LIBRARY.get_compatibility_markdown(ckpt_id, lora_id)
    lr = LIBRARY.get_lora(lora_id)
    if not lr: return 0.85, "*Nenhum LoRA ativo.*", compat_md
    trig = lr["trigger_words"] or "Sem trigger words."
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


def stop_batch(request: gr.Request = None):
    if not stop_job(getattr(request, "session_hash", None)):
        return "Nenhuma geração ativa.", get_recent_logs()
    return "Parada solicitada! Interrompendo...", get_recent_logs()


def on_gallery_select(batch_meta, evt: gr.SelectData):
    if not batch_meta or evt.index >= len(batch_meta): return "", -1
    item = batch_meta[evt.index]
    return item.get("path", ""), item.get("seed", -1)


def send_selected_to_editor(path: str):
    if not path or not os.path.exists(path): return gr.update(), "Selecione uma imagem na galeria."
    img = Image.open(path).convert("RGB")
    return img, f"Imagem enviada para Editar: {os.path.basename(path)}"


def export_zip(batch_meta):
    if not batch_meta: return None, "Nenhuma imagem no lote."
    paths = [m["path"] for m in batch_meta if "path" in m]
    zpath = create_batch_zip(paths, PIPE_ENGINE.output_dir)
    if not zpath: return None, "Arquivos não encontrados."
    return zpath, f"ZIP pronto ({len(paths)} imagens + metadados)."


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
    pos_upd = gr.update(choices=pos_names, value=select_pos_preset) if select_pos_preset else gr.update(choices=pos_names)
    backup_upd = gr.update(value=LIBRARY.export_backup_zip())
    return ckpt_upd, rem_ckpt_upd, lora_upd, rem_lora_upd, pos_upd, backup_upd, LIBRARY.summary_html()


def handle_add_checkpoint(name, source, family, validate_now, cur_lora_id):
    try:
        new_id, msg = LIBRARY.add_checkpoint(name, source, family, validate_now, ENGINE.civitai_token, ENGINE.civitai_red_token)
        compat = LIBRARY.get_compatibility_markdown(new_id, cur_lora_id)
        return (*_library_refresh_outputs(select_ckpt=new_id), compat, "", "", msg)
    except Exception as exc:
        return (gr.update(),)*6 + (LIBRARY.summary_html(), gr.update(), name, source, f"ERRO: {exc}")


def handle_add_lora(name, source, weight, triggers, family_override, validate_now, cur_ckpt_id):
    try:
        new_id, msg = LIBRARY.add_lora(name, source, float(weight), triggers, family_override, validate_now, ENGINE.civitai_token, ENGINE.civitai_red_token)
        lr = LIBRARY.get_lora(new_id)
        trig_hint = f"**Triggers:** `{lr['trigger_words'] or 'Nenhuma'}`" if lr else "*Nenhum LoRA.*"
        compat = LIBRARY.get_compatibility_markdown(cur_ckpt_id, new_id)
        return (*_library_refresh_outputs(select_lora=new_id), float(weight), trig_hint, compat, "", "", "", msg)
    except Exception as exc:
        return (gr.update(),)*6 + (LIBRARY.summary_html(), gr.update(),)*4 + (name, source, triggers, f"ERRO: {exc}")


def edit_fields(lid):
    item = LIBRARY.get_lora(lid)
    if not item: return "", "", "", "Não identificada", "", .85
    return (item["name"], item["source"], item.get("base_hint", ""),
            item["family"] if item.get("manual_family") else LORA_FAMILY_CHOICES[0],
            item["trigger_words"], item["default_weight"])


def update_lora(lid, name, source, base, family, triggers, weight, ckpt, active):
    try: LIBRARY.edit_lora(lid, name, source, base, family, triggers, weight)
    except (TypeError, ValueError, OSError) as exc: raise gr.Error(str(exc))
    _, hint, compat = on_model_or_lora_change(ckpt, active)
    return (*_library_refresh_outputs(), weight if active == lid else gr.update(), hint, compat, f"{name} atualizado. {LIBRARY.sync_status}")


def extra_hint(lid, ckpt):
    item = LIBRARY.get_lora(lid)
    if not item: return ""
    family = LIBRARY.get_checkpoint(ckpt)["family"]
    label = "Mesma família" if family == item["family"] else f"Treinado em {item['family']}"
    return f"{label} · Triggers `{item['trigger_words'] or '—'}`"


def refresh_mix(editor, *ids):
    options = LIBRARY.get_lora_choices()
    valid = {k for _, k in options}
    return (gr.update(choices=options[1:], value=editor if editor in valid else None),
            *(gr.update(choices=options, value=lid if lid in valid else "none") for lid in ids))


def handle_reclassify_loras(cur_ckpt_id, cur_lora_id):
    msg = LIBRARY.reclassify_saved_loras(ENGINE.civitai_token, ENGINE.civitai_red_token)
    compat = LIBRARY.get_compatibility_markdown(cur_ckpt_id, cur_lora_id)
    return (*_library_refresh_outputs(select_ckpt=cur_ckpt_id, select_lora=cur_lora_id), compat, msg)


def handle_remove_checkpoint(ckpt_id, cur_lora_id):
    msg = LIBRARY.remove_checkpoint(ckpt_id)
    compat = LIBRARY.get_compatibility_markdown("juggernaut_v9", cur_lora_id)
    return (*_library_refresh_outputs(select_ckpt="juggernaut_v9"), compat, msg)


def handle_remove_lora(lora_id, cur_ckpt_id):
    msg = LIBRARY.remove_lora(lora_id)
    compat = LIBRARY.get_compatibility_markdown(cur_ckpt_id, "none")
    return (*_library_refresh_outputs(select_lora="none"), 0.85, "*Nenhum LoRA.*", compat, msg)


def handle_save_positive_preset(preset_name, preset_text):
    try:
        msg = LIBRARY.save_positive_preset(preset_name, preset_text)
        return (*_library_refresh_outputs(select_pos_preset=preset_name.strip()), "", msg)
    except Exception as exc:
        return (gr.update(),)*6 + (LIBRARY.summary_html(), preset_name, f"ERRO: {exc}")


def handle_import_library(file_obj):
    if file_obj is None:
        return (gr.update(),)*6 + (LIBRARY.summary_html(), gr.update(), "Selecione .zip ou .json.")
    try:
        fpath = file_obj.name if hasattr(file_obj, "name") else str(file_obj)
        msg = LIBRARY.import_backup_file(fpath)
        return (*_library_refresh_outputs(), gr.update(), msg)
    except Exception as exc:
        return (gr.update(),)*6 + (LIBRARY.summary_html(), gr.update(), f"ERRO: {exc}")


def apply_civitai_tokens(token_com: str, token_red: str):
    msgs = []
    if token_com and token_com.strip(): msgs.append(ENGINE.set_civitai_token(token_com))
    if token_red and token_red.strip(): msgs.append(ENGINE.set_civitai_red_token(token_red))
    return ENGINE.get_status_text(), " | ".join(msgs) or "Chaves mantidas.", get_recent_logs()


def preload_ip_adapter(mode: str, ckpt_id: str, use_offload: bool, use_vae_fp16_fix: bool):
    ckpt = LIBRARY.get_checkpoint(ckpt_id)
    PIPE_ENGINE.ensure_base_model(ckpt["source"], bool(use_offload), use_vae_fp16_fix=bool(use_vae_fp16_fix))
    PIPE_ENGINE.ensure_ip_adapter(mode, 0.65)
    return ENGINE.get_status_text(), f"IP-Adapter ({mode}) pronto.", get_recent_logs()


# ============================================================
# BUILD UI PRINCIPAL
# ============================================================

def build_ui() -> gr.Blocks:
    default_pos_name = "Vazio (100% Manual)"
    default_pos_text = LIBRARY.positive_presets.get(default_pos_name, "")
    initial_compat = LIBRARY.get_compatibility_markdown("juggernaut_v9", "none")
    initial_backup_zip = LIBRARY.export_backup_zip()
    offload_label = ("Economizar VRAM (CPU Offload — automático p/ T4/≤16GB)"
                     if ENGINE.recommended_offload
                     else "Economizar VRAM (CPU Offload — opcional na L4/24GB+)")

    with gr.Blocks(title="Dolly Studio 4.0", fill_width=True, css="""
        .dolly-head {font-size:1.5rem;font-weight:700;text-align:center;margin-bottom:1rem;}
        .dolly-head span {color:#e91e63;}
        .transfer-list div {display:flex;align-items:center;gap:0.5rem;padding:0.25rem 0;}
        .transfer-list b {min-width:180px;}
        .transfer-list span {color:#666;font-size:0.85rem;}
        #video-model-dd {font-weight:600;}
        #vram-estimate {font-size:0.85rem;color:#666;}
    """) as demo:
        gr.HTML(f'<div class="dolly-head"><b>Dolly <span>Studio</span></b>'
                f'<small>4.0 · Imagem &amp; Vídeo &nbsp; / &nbsp; {ENGINE.gpu_name}{" · %.0f GB" % ENGINE.vram_gb if ENGINE.vram_gb else ""}</small></div>')

        batch_state = gr.State([])
        selected_path_state = gr.State("")

        with gr.Tabs() as tabs:
            # ==================== ABA 1: CRIAR (Imagem) ====================
            with gr.Tab("Criar"):
                with gr.Row(elem_id="workspace", equal_height=False):
                    with gr.Column(scale=5, min_width=340, elem_id="controls"):
                        with gr.Row():
                            ckpt_dd = gr.Dropdown(choices=LIBRARY.get_checkpoint_choices(), value="juggernaut_v9",
                                                  label="Modelo", min_width=155, scale=5)
                            preload_btn = gr.Button("Pré-carregar na GPU", size="sm", scale=0, min_width=145, elem_id="preload")
                        with gr.Accordion("LoRAs simultâneos · 0/4", open=False, elem_id="lora-panel") as lora_panel:
                            mix_fields, mix_ids, mix_hints = [], [], []
                            for number in range(1, 5):
                                with gr.Row():
                                    selector = gr.Dropdown(choices=LIBRARY.get_lora_choices(), value="none",
                                                           label=f"LoRA {number}", elem_id="primary-lora" if number==1 else f"extra-{number}",
                                                           min_width=145, scale=3)
                                    weight = gr.Slider(.1, 1.5, value=.85, step=.05, label="Peso", min_width=110, scale=2)
                                    trigger = gr.Checkbox(value=True, label="Triggers", min_width=84)
                                hint = gr.Markdown("")
                                if number == 1:
                                    lora_dd, lora_weight_slider, auto_triggers = selector, weight, trigger
                                    lora_hint_md = hint
                                    compat_banner_md = gr.Markdown("")
                                else:
                                    mix_fields.extend([selector, weight, trigger])
                                    mix_ids.append(selector)
                                    mix_hints.append(hint)
                            compare_lora = gr.Checkbox(value=False, label="Comparar pesos LoRA 1 · 0,4 / 0,7 / 1,0")
                        character_prompt = gr.Textbox(label="Prompt", lines=5, max_lines=12,
                            placeholder="Descreva a imagem que você quer criar…", elem_id="mainprompt")
                        with gr.Row():
                            quality_profile = gr.Dropdown(QUALITY_PROFILE_CHOICES, value="balanced", label="Qualidade", min_width=120)
                            res_choice = gr.Dropdown(RESOLUTION_CHOICES, value="sq_1024", label="Formato", min_width=138)
                            num_images = gr.Number(value=1, minimum=1, maximum=16, precision=0, label="Imagens", min_width=82, scale=0)
                        with gr.Row(elem_id="create-actions"):
                            gen_btn = gr.Button("Gerar imagem", variant="primary", scale=4, min_width=160)
                            stop_btn = gr.Button("Parar", scale=1, min_width=70)
                        with gr.Accordion("Cena, estilo e tradução", open=False):
                            scene_action_prompt = gr.Textbox(label="Ação", lines=2)
                            environment_prompt = gr.Textbox(label="Ambiente", lines=2)
                            with gr.Row():
                                translate_pt = gr.Dropdown([("Automática", "auto"), ("Português", "pt"), ("Desligada", "off")],
                                                           value="auto", label="Tradução", min_width=130)
                                pos_preset_dd = gr.Dropdown(choices=LIBRARY.get_positive_preset_names(),
                                                            value=default_pos_name, label="Preset", min_width=130)
                            positive_tech_prompt = gr.Textbox(label="Detalhes técnicos", lines=2, value=default_pos_text)
                            with gr.Row():
                                style_assist = gr.Dropdown(list(STYLE_PRESETS), value="Livre (sem estilo extra)", label="Estilo", min_width=125)
                                camera_assist = gr.Dropdown(list(CAMERA_PRESETS), value="Livre", label="Lente", min_width=125)
                            with gr.Row():
                                lighting_assist = gr.Dropdown(list(LIGHTING_PRESETS), value="Livre", label="Luz", min_width=125)
                                env_assist = gr.Dropdown(list(ENVIRONMENT_PRESETS), value="Livre", label="Cenário", min_width=125)
                            with gr.Row():
                                apply_assist_btn = gr.Button("Aplicar ao texto")
                                clear_tech_btn = gr.Button("Limpar detalhes")
                        with gr.Accordion("Parâmetros e seed", open=False) as advanced:
                            effective = gr.Markdown(profile_summary("balanced", "none", "dpmpp_2m_karras", 28, 5.5, False))
                            with gr.Row():
                                seed_in = gr.Number(value=-1, precision=0, label="Seed (-1 sorteia)")
                                random_seed = gr.Button("Sortear no próximo lote")
                            with gr.Group(visible=False) as manual_panel:
                                create_accel = gr.Dropdown(ACCEL_CHOICES, value="none", label="Acelerador")
                                create_sampler = gr.Dropdown(SAMPLER_CHOICES, value="dpmpp_2m_karras", label="Sampler")
                                create_steps = gr.Slider(4, 50, value=28, step=1, label="Passos")
                                create_cfg = gr.Slider(0, 12, value=5.5, step=.1, label="CFG")
                                manual_face_fix = gr.Checkbox(value=False, label="Refinar rostos")
                            face_strength = gr.Slider(.2, .6, value=.38, step=.02, label="Força do refino facial")
                            with gr.Group(visible=False) as size_panel:
                                custom_w = gr.Slider(512, 1536, value=1024, step=64, label="Largura")
                                custom_h = gr.Slider(512, 1536, value=1024, step=64, label="Altura")
                        with gr.Accordion("Prompt final e negativo", open=False):
                            preview_prompt_btn = gr.Button("Montar prévia")
                            token_info_md = gr.Markdown()
                            use_edited_final = gr.Checkbox(value=False, label="Usar textos abaixo em vez do prompt principal")
                            edited_pos_prompt = gr.Textbox(label="Positivo", lines=4, interactive=True)
                            edited_neg_prompt = gr.Textbox(label="Negativo", lines=3, interactive=True)
                        with gr.Accordion("Testes salvos", open=False):
                            with gr.Row():
                                recipe_name = gr.Textbox(label="Nome", min_width=120)
                                save_recipe_btn = gr.Button("Salvar", min_width=90)
                            with gr.Row():
                                recipe_dd = gr.Dropdown(choices=sorted(LIBRARY.recipes), value=None, label="Configuração", min_width=120)
                                load_recipe_btn = gr.Button("Carregar", min_width=90)
                            recipe_status = gr.Markdown(LIBRARY.sync_status)
                    with gr.Column(scale=7, min_width=320, elem_id="viewer"):
                        gallery = gr.Gallery(show_label=False, columns=2, height=430, elem_id="results", interactive=False)
                        status_box = gr.Textbox(show_label=False, lines=1, max_lines=4, interactive=False,
                                                elem_id="job-status", value="Pronto para criar")
                        with gr.Accordion("Detalhes da execução", open=False):
                            live_log_box = gr.Textbox(show_label=False, value=get_recent_logs(), lines=7,
                                                      max_lines=14, interactive=False, autoscroll=True)
                            with gr.Row():
                                refresh_log_btn = gr.Button("Atualizar", size="sm")
                                clear_log_btn = gr.Button("Limpar", size="sm")
                        send_video = gr.Button("🎬 Enviar para Vídeo", size="sm")
                        with gr.Accordion("Ações da galeria", open=False):
                            selected_seed_box = gr.Number(value=-1, precision=0, label="Seed selecionada", interactive=False)
                            with gr.Row():
                                use_seed_btn = gr.Button("Fixar seed")
                                send_edit_btn = gr.Button("Editar")
                                zip_btn = gr.Button("Preparar ZIP")
                            zip_file = gr.File(label="Baixar lote")

            # ==================== ABA 2: EDITAR & INPAINT ====================
            with gr.Tab("Editar", id="editor"):
                gr.Markdown("Usa **Modelo Base** e **LoRA** da Aba 1. Pinte a área para Inpaint ou transforme toda a imagem (Img2Img).")
                with gr.Row():
                    with gr.Column(scale=1):
                        edit_editor = gr.ImageEditor(type="pil", label="Imagem Base (pinte para Inpaint)", height=440)
                        edit_mode = gr.Radio(choices=[("Editar área pintada (Inpaint)", "inpaint"),
                                                       ("Transformar imagem inteira (Img2Img)", "img2img")],
                                             value="inpaint", label="Modo")
                        edit_prompt = gr.Textbox(label="O que gerar/alterar (PT ou EN)", lines=3,
                                                 placeholder="Ex.: carro esportivo prata no asfalto molhado, luz realista...")
                        with gr.Row():
                            edit_strength = gr.Slider(0.15, 0.99, value=0.72, step=0.02, label="Força da Alteração")
                            edit_blur = gr.Slider(0, 32, value=12, step=2, label="Suavização Borda")
                        with gr.Row():
                            edit_translate = gr.Checkbox(value=True, label="Traduzir PT → EN")
                            edit_face_fix = gr.Checkbox(value=False, label="Auto-Fix Rosto pós-edição")
                        edit_btn = gr.Button("Aplicar Edição", variant="primary")
                    with gr.Column(scale=1):
                        edit_gallery = gr.Gallery(label="Resultado", columns=1, height=520)
                        edit_to_video = gr.Button("🎬 Animar Edição")
                        edit_status = gr.Textbox(label="Log de Edição", lines=4, interactive=False)

            # ==================== ABA 3: REFERÊNCIA (IP-Adapter) ====================
            with gr.Tab("Referência"):
                gr.Markdown("Usa **Modelo Base** da Aba 1 + **IP-Adapter ViT-H** (baixado sob demanda).")
                with gr.Row():
                    with gr.Column(scale=1):
                        ref_mode = gr.Radio(choices=[("Rosto/Pessoa (Plus-Face)", "face"),
                                                      ("Carro/Objeto/Estilo (Plus)", "plus")],
                                            value="face", label="Tipo de Referência")
                        ref_image = gr.Image(type="pil", label="Imagem de Referência", height=260)
                        with gr.Row():
                            auto_crop = gr.Checkbox(value=True, label="Recortar rosto automaticamente")
                            ip_scale = gr.Slider(0.15, 1.0, value=0.65, step=0.05, label="Fidelidade")
                        target_editor = gr.ImageEditor(type="pil", label="(Opcional) Foto Destino — pinte região", height=300)
                        ref_prompt = gr.Textbox(label="Descrição da Cena/Iluminação (PT ou EN)", lines=3,
                                                placeholder="Ex.: retrato de homem na rua à tarde, luz dourada, lente 85mm...")
                        with gr.Row():
                            ref_res = gr.Dropdown(choices=[c for c in RESOLUTION_CHOICES if c[1] != "custom"],
                                                  value="port_896", label="Formato (Nova Cena)")
                            target_strength = gr.Slider(0.30, 0.95, value=0.75, step=0.05, label="Força no Destino")
                            ref_translate = gr.Checkbox(value=True, label="Traduzir PT → EN")
                        ref_btn = gr.Button("Gerar com Referência", variant="primary")
                    with gr.Column(scale=1):
                        ref_gallery = gr.Gallery(label="Resultado", columns=1, height=540)
                        ref_status = gr.Textbox(label="Log IP-Adapter", lines=5, interactive=False)

            # ==================== ABA 4: COMPOSIÇÃO MULTI-SUJEITO ====================
            with gr.Tab("Composição"):
                gr.Markdown("Separa dois elementos em zonas isoladas (ex.: Pessoa + Carro) para evitar vazamento.")
                with gr.Row():
                    with gr.Column(scale=1):
                        multi_scene = gr.Textbox(label="Cenário/Iluminação (comum)", lines=2,
                                                 placeholder="Ex.: rua molhada à noite, luzes de postes, foto 35mm...")
                        multi_layout = gr.Radio(choices=[("Lado a Lado (A:Esq|B:Dir)", "left_right"),
                                                          ("Primeiro Plano + Fundo (A:Centro|B:Fundo)", "center_bg"),
                                                          ("Superior + Inferior (A:Cima|B:Baixo)", "top_bottom")],
                                                value="left_right", label="Divisão Espacial")
                        multi_sub_a = gr.Textbox(label="Sujeito A (ex.: Pessoa)", lines=3,
                                                 placeholder="Ex.: homem de 28 anos, jaqueta verde, calça jeans...")
                        multi_sub_b = gr.Textbox(label="Sujeito B (ex.: Carro/Objeto)", lines=3,
                                                 placeholder="Ex.: carro hatchback prata, faróis acesos...")
                        with gr.Row():
                            multi_res = gr.Dropdown(choices=[c for c in RESOLUTION_CHOICES if c[1] != "custom"],
                                                    value="land_1152", label="Formato")
                            multi_strength = gr.Slider(0.35, 0.78, value=0.58, step=0.02, label="Força Refino Zona")
                        with gr.Row():
                            multi_translate = gr.Checkbox(value=True, label="Traduzir PT → EN")
                            multi_face_fix = gr.Checkbox(value=True, label="Auto-Fix Rosto")
                        multi_btn = gr.Button("Compor Cena Multi-Sujeito", variant="primary")
                    with gr.Column(scale=1):
                        multi_gallery = gr.Gallery(label="Evolução (1.Base → 2.Zona A → 3.Final)", columns=2, height=540)
                        multi_status = gr.Textbox(label="Log Multi-Sujeito", lines=4, interactive=False)

            # ==================== ABA 5: BIBLIOTECA ====================
            with gr.Tab("Biblioteca") as library_tab:
                video_entry, video_saved, video_removed = library_panel(GPU_QUEUE)
                library_downloads = transfer_panel(library_tab, "library")
                lib_summary = gr.HTML(LIBRARY.summary_html(), elem_id="compatibility")
                lib_status = gr.Textbox(label="Biblioteca", show_label=False, lines=1, max_lines=3,
                                        interactive=False, placeholder="Escolha cadastro para editar ou adicione modelo.")
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1):
                        gr.Markdown("### Editar LoRA (Imagem)")
                        edit_lid = gr.Dropdown(choices=LIBRARY.get_removable_lora_choices(), value=None,
                                               label="LoRA salvo", elem_id="edit-lora")
                        edit_name = gr.Textbox(label="Nome")
                        edit_source = gr.Textbox(label="Link ou caminho")
                        with gr.Row():
                            edit_base = gr.Textbox(label="Modelo de treino")
                            edit_family = gr.Dropdown(LORA_FAMILY_CHOICES, value="Não identificada", label="Família")
                        edit_triggers = gr.Textbox(label="Triggers (vírgula)", lines=2, elem_id="edit-tags")
                        edit_weight = gr.Slider(.1, 1.5, value=.85, step=.05, label="Peso padrão")
                        save_lora_changes = gr.Button("Salvar alterações", variant="primary")
                        reclassify_btn = gr.Button("Reclassificar famílias automáticas")
                    with gr.Column(scale=1):
                        gr.Markdown("### Cadastrar Checkpoint")
                        new_ckpt_name = gr.Textbox(label="Apelido", placeholder="Ex.: Pony Diffusion V6 XL")
                        new_ckpt_src = gr.Textbox(label="URL Civitai/HF ou .safetensors",
                                                  placeholder="https://civitai.com/api/download/models/...")
                        with gr.Row():
                            new_ckpt_family = gr.Dropdown(choices=CHECKPOINT_FAMILIES, value="SDXL 1.0", label="Família")
                            new_ckpt_validate = gr.Checkbox(value=False, label="Baixar e validar agora")
                        add_ckpt_btn = gr.Button("Salvar Checkpoint", variant="primary")
                        gr.Markdown("---")
                        gr.Markdown("### Cadastrar LoRA (Imagem)")
                        new_lora_name = gr.Textbox(label="Apelido", placeholder="Ex.: Teen Titans / Estilo Pixar")
                        new_lora_src = gr.Textbox(label="URL Civitai/HF ou .safetensors",
                                                  placeholder="https://civitai.com/api/download/models/...")
                        with gr.Row():
                            new_lora_w = gr.Slider(0.1, 1.5, value=0.85, step=0.05, label="Peso Padrão")
                            new_lora_family = gr.Dropdown(choices=LORA_FAMILY_CHOICES, value="Auto (detectar)", label="Família")
                        new_lora_validate = gr.Checkbox(value=True, label="Baixar, detectar família e extrair triggers")
                        new_lora_triggers = gr.Textbox(label="Trigger Words (opcional)", placeholder="Ex.: raventt, purple cape")
                        add_lora_btn = gr.Button("Salvar LoRA", variant="primary")
                with gr.Row(equal_height=False):
                    with gr.Column():
                        gr.Markdown("### Remover da biblioteca")
                        with gr.Row():
                            rem_ckpt_dd = gr.Dropdown(choices=LIBRARY.get_removable_checkpoint_choices(), label="Checkpoint customizado")
                            rem_ckpt_btn = gr.Button("Remover Checkpoint")
                        with gr.Row():
                            rem_lora_dd = gr.Dropdown(choices=LIBRARY.get_removable_lora_choices(), label="LoRA salvo")
                            rem_lora_btn = gr.Button("Remover LoRA")
                        gr.Markdown("### + Salvar Preset Prompt Positivo (Caixa 4)")
                        with gr.Row():
                            new_pos_name = gr.Textbox(label="Nome do Preset", placeholder="Ex.: Minha Config Foto Rua")
                            save_pos_btn = gr.Button("Salvar Caixa 4 Atual como Preset")
                    with gr.Column():
                        gr.Markdown("### Backup portátil")
                        with gr.Row():
                            export_lib_btn = gr.DownloadButton(label="Baixar Backup (.ZIP)", value=initial_backup_zip, variant="primary")
                            import_lib_file = gr.File(label="Importar Backup (.ZIP/.JSON)", file_types=[".zip", ".json"])
                        gr.Markdown("ZIP contém cadastros, presets, configs. Pesos em GB ficam separados. Mesclar conserva itens atuais.")
                        merge_btn = gr.Button("Mesclar backup com biblioteca")
                        refresh_library_btn = gr.Button("Atualizar cadastros e ZIP desta sessão")

            # ==================== ABA 6: SISTEMA ====================
            with gr.Tab("Sistema") as system_tab:
                system_downloads = transfer_panel(system_tab, "system")
                gr.Markdown("Controles técnicos, chaves API (.com/.red) e manutenção.")
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### Parâmetros de Renderização (Abas 2–4)")
                        with gr.Row():
                            manual_accel = gr.Dropdown(choices=ACCEL_CHOICES, value="none", label="Acelerador (Abas 2–4)")
                            manual_sampler = gr.Dropdown(choices=SAMPLER_CHOICES, value="dpmpp_2m_karras", label="Sampler")
                        with gr.Row():
                            manual_steps = gr.Slider(4, 50, value=28, step=1, label="Passos")
                            manual_cfg = gr.Slider(1.0, 12.0, value=5.5, step=0.1, label="CFG Scale")
                            other_seed = gr.Number(value=-1, precision=0, label="Seed Abas 2–4 (-1 = aleatória)")
                        negative_base = gr.Textbox(label="Prompt Negativo Base", lines=2,
                            value="low quality, worst quality, blurry, watermark, text, deformed, bad anatomy, extra limbs")
                        with gr.Row():
                            anatomy_boost = gr.Checkbox(value=True, label="Reforço anatomia automático")
                            use_family_tags = gr.Checkbox(value=True, label="Auto-tags Família (Pony/Illustrious/NoobAI)")
                        with gr.Row():
                            img_format = gr.Radio(["PNG", "JPEG", "WEBP"], value="PNG", label="Formato Saída")
                            img_quality = gr.Slider(70, 100, value=95, step=1, label="Qualidade JPG/WEBP")
                        with gr.Row():
                            use_offload = gr.Checkbox(value=ENGINE.recommended_offload, label=offload_label)
                            use_vae_fp16_fix = gr.Checkbox(value=False, label="VAE FP16-Fix na T4 (decode rápido)")
                    with gr.Column(scale=1):
                        gr.Markdown("### Telemetria, Segurança, Manutenção")
                        sys_status = gr.Textbox(label="Telemetria (GPU/VRAM/VAE/PEFT/Disco/Tokens)",
                                                value=ENGINE.get_status_text(), lines=10, interactive=False)
                        with gr.Row():
                            refresh_sys_btn = gr.Button("Atualizar Telemetria")
                            clear_vram_btn = gr.Button("Limpar VRAM", variant="stop")
                            clear_disk_btn = gr.Button("Limpar Cache Disco")
                        gr.Markdown("### Autenticação Civitai (.com e .red — roteamento automático)")
                        with gr.Row():
                            civitai_token_in = gr.Textbox(label="API Key civitai.com", placeholder="Chave .com (só RAM)", type="password")
                            civitai_red_token_in = gr.Textbox(label="API Key civitai.red", placeholder="Chave .red (só RAM)", type="password")
                        apply_token_btn = gr.Button("Aplicar Chaves")
                        gr.Markdown("### Pré-carregamento & Google Drive")
                        with gr.Row():
                            preload_face_btn = gr.Button("Pré-baixar IP-Adapter Face")
                            preload_plus_btn = gr.Button("Pré-baixar IP-Adapter Plus")
                        drive_toggle = gr.Checkbox(value=False, label="Salvar imagens automaticamente no Google Drive")
                        sys_msg = gr.Textbox(label="Retorno do Sistema", interactive=False)

            # ==================== ABA 7: VÍDEO ====================
            with gr.Tab("Vídeo", id="video") as video_tab:
                build_video(GPU_QUEUE, tabs, edit_editor, send_video, edit_to_video,
                            selected_path_state, batch_state, edit_gallery, video_tab)
            
            # Atualizações cruzadas
            for event in (video_saved, video_removed):
                event.success(LIBRARY.export_backup_zip, outputs=export_lib_btn, **GPU_QUEUE)
            library_tab.select(lambda: gr.update(choices=video_choices(), value=None), outputs=video_entry, queue=False)

        # ==================== EVENTOS PRINCIPAIS ====================
        quality_profile.change(lambda v: gr.update(visible=v == "manual"), quality_profile, manual_panel, queue=False)
        res_choice.change(lambda v: gr.update(visible=v == "custom"), res_choice, size_panel, queue=False)
        quality_profile.input(lambda v: gr.update(open=True) if v == "manual" else gr.update(), quality_profile, advanced, queue=False)
        res_choice.input(lambda v: gr.update(open=True) if v == "custom" else gr.update(), res_choice, advanced, queue=False)
        selectors = [lora_dd, *mix_ids]
        gr.on(triggers=[c.change for c in selectors], fn=mix_label, inputs=selectors,
              outputs=lora_panel, queue=False, show_progress="hidden")
        lora_dd.change(lambda: False, outputs=compare_lora, queue=False)
        summary_inputs = [quality_profile, create_accel, create_sampler, create_steps, create_cfg, manual_face_fix]
        for comp in summary_inputs:
            comp.change(fn=profile_summary, inputs=summary_inputs, outputs=effective, queue=False)
        use_edited_final.change(
            lambda a: gr.update(label="Prompt principal · ignorado" if a else "Prompt"),
            use_edited_final, character_prompt, queue=False)
        compare_lora.change(
            lambda a: (gr.update(interactive=not a), gr.update(value="Comparar 3 pesos" if a else "Gerar imagem")),
            compare_lora, [num_images, gen_btn], queue=False)
        random_seed.click(fn=lambda: -1, outputs=seed_in, queue=False)
        for field in (edited_pos_prompt, edited_neg_prompt):
            field.input(fn=count_edited, inputs=[ckpt_dd, edited_pos_prompt, edited_neg_prompt],
                        outputs=token_info_md, trigger_mode="always_last")
        ckpt_dd.change(fn=on_ckpt_change_only, inputs=[ckpt_dd, lora_dd], outputs=[compat_banner_md])
        lora_dd.input(fn=on_model_or_lora_change, inputs=[ckpt_dd, lora_dd],
                      outputs=[lora_weight_slider, lora_hint_md, compat_banner_md])
        pos_preset_dd.input(fn=on_positive_preset_select, inputs=[pos_preset_dd], outputs=[positive_tech_prompt])
        apply_assist_btn.click(fn=apply_scene_assistants,
                               inputs=[style_assist, camera_assist, lighting_assist, env_assist, environment_prompt],
                               outputs=[environment_prompt, positive_tech_prompt])
        clear_tech_btn.click(fn=lambda: "", outputs=[positive_tech_prompt])
        preview_prompt_btn.click(fn=build_preview_prompt,
            inputs=[ckpt_dd, lora_dd, character_prompt, scene_action_prompt, environment_prompt,
                    positive_tech_prompt, translate_pt, auto_triggers, style_assist, negative_base,
                    anatomy_boost, use_family_tags, *mix_fields],
            outputs=[edited_pos_prompt, edited_neg_prompt, token_info_md, live_log_box])
        
        creation_fields = [ckpt_dd, lora_dd, lora_weight_slider, quality_profile, res_choice, num_images,
            character_prompt, scene_action_prompt, environment_prompt, positive_tech_prompt,
            translate_pt, auto_triggers, style_assist, use_edited_final, edited_pos_prompt, edited_neg_prompt,
            create_accel, create_sampler, create_steps, create_cfg, seed_in, negative_base,
            anatomy_boost, use_family_tags, custom_w, custom_h, manual_face_fix, face_strength,
            img_format, img_quality]
        save_recipe_btn.click(fn=store_creation, inputs=[recipe_name, *creation_fields, *mix_fields],
            outputs=[recipe_dd, recipe_status, export_lib_btn, lib_summary], **GPU_QUEUE)
        load_recipe_btn.click(fn=restore_creation, inputs=recipe_dd,
            outputs=[*creation_fields, *mix_fields, recipe_name, lora_hint_md, compat_banner_md, recipe_status, pos_preset_dd], **GPU_QUEUE)
        preload_btn.click(fn=preload_creation, inputs=[ckpt_dd, lora_dd, lora_weight_slider,
            *summary_inputs, use_offload, use_vae_fp16_fix, *mix_fields], outputs=[status_box, live_log_box],
            show_progress="hidden", **GPU_QUEUE)
        gen_btn.click(fn=lambda: ("", -1, None), outputs=[selected_path_state, selected_seed_box, zip_file], queue=False)
        gen_btn.click(fn=run_txt2img, **GPU_QUEUE,
            inputs=[*creation_fields, use_offload, use_vae_fp16_fix, compare_lora, *mix_fields],
            show_progress_on=[gallery],
            outputs=[gallery, status_box, batch_state, edited_pos_prompt, edited_neg_prompt, token_info_md, live_log_box])
        stop_btn.click(fn=stop_batch, queue=False, outputs=[status_box, live_log_box])
        refresh_log_btn.click(fn=get_recent_logs, outputs=[live_log_box])
        clear_log_btn.click(fn=clear_ui_logs, outputs=[live_log_box])
        gallery.select(fn=on_gallery_select, inputs=[batch_state], outputs=[selected_path_state, selected_seed_box])
        use_seed_btn.click(fn=lambda s: s, inputs=[selected_seed_box], outputs=[seed_in])
        send_edit_btn.click(fn=send_selected_to_editor, inputs=[selected_path_state], outputs=[edit_editor, status_box])
        zip_btn.click(fn=export_zip, inputs=[batch_state], outputs=[zip_file, status_box])
        edit_btn.click(**GPU_QUEUE, fn=run_edit_inpaint,
            inputs=[edit_editor, edit_mode, ckpt_dd, lora_dd, lora_weight_slider, edit_prompt, edit_translate,
                    edit_strength, edit_blur, edit_face_fix, manual_accel, manual_sampler, manual_steps,
                    manual_cfg, other_seed, negative_base, anatomy_boost, img_format, img_quality, use_offload, use_vae_fp16_fix],
            outputs=[edit_gallery, edit_status])
        edit_to_video.click(selected_image, [selected_path_state, batch_state], [img, tabs], queue=False)
        send_video.click(selected_image, [selected_path_state, batch_state], [img, tabs], queue=False)
        ref_btn.click(**GPU_QUEUE, fn=run_ip_adapter_generation,
            inputs=[ref_mode, ref_image, auto_crop, ip_scale, target_editor, target_strength, ckpt_dd, lora_dd, lora_weight_slider,
                    ref_prompt, ref_translate, ref_res, manual_accel, manual_sampler, manual_steps, manual_cfg, other_seed,
                    negative_base, anatomy_boost, img_format, img_quality, use_offload, use_vae_fp16_fix],
            outputs=[ref_gallery, ref_status])
        multi_btn.click(**GPU_QUEUE, fn=run_multi_subject_composer,
            inputs=[multi_scene, multi_layout, multi_sub_a, multi_sub_b, multi_strength, multi_res,
                    multi_face_fix, multi_translate, ckpt_dd, lora_dd, lora_weight_slider,
                    manual_accel, manual_sampler, manual_steps, manual_cfg, other_seed,
                    negative_base, anatomy_boost, img_format, img_quality, use_offload, use_vae_fp16_fix],
            outputs=[multi_gallery, multi_status])
        add_ckpt_btn.click(fn=handle_add_checkpoint, inputs=[new_ckpt_name, new_ckpt_src, new_ckpt_family, new_ckpt_validate, lora_dd],
            outputs=[*_library_refresh_outputs()[0:7], compat_banner_md, new_ckpt_name, new_ckpt_src, lib_status], **GPU_QUEUE)
        add_lora_btn.click(fn=handle_add_lora, inputs=[new_lora_name, new_lora_src, new_lora_w, new_lora_triggers, new_lora_family, new_lora_validate, ckpt_dd],
            outputs=[*_library_refresh_outputs()[0:7], new_lora_w, lora_hint_md, compat_banner_md, new_lora_name, new_lora_src, new_lora_triggers, lib_status], **GPU_QUEUE)
        save_lora_changes.click(fn=update_lora, inputs=[edit_lid, edit_name, edit_source, edit_base, edit_family, edit_triggers, edit_weight, ckpt_dd, lora_dd],
            outputs=[*_library_refresh_outputs(), lora_weight_slider, lora_hint_md, compat_banner_md, lib_status], **GPU_QUEUE)
        reclassify_btn.click(fn=handle_reclassify_loras, inputs=[ckpt_dd, lora_dd], outputs=[*_library_refresh_outputs()[0:7], compat_banner_md, lib_status], **GPU_QUEUE)
        rem_ckpt_btn.click(fn=handle_remove_checkpoint, inputs=[rem_ckpt_dd, lora_dd], outputs=[*_library_refresh_outputs()[0:7], compat_banner_md, lib_status], **GPU_QUEUE)
        rem_lora_btn.click(fn=handle_remove_lora, inputs=[rem_lora_dd, ckpt_dd], outputs=[*_library_refresh_outputs()[0:7], lora_weight_slider, lora_hint_md, compat_banner_md, lib_status], **GPU_QUEUE)
        save_pos_btn.click(fn=handle_save_positive_preset, inputs=[new_pos_name, positive_tech_prompt],
            outputs=[*_library_refresh_outputs()[4:7], new_pos_name, lib_status], **GPU_QUEUE)
        import_lib_file.change(fn=handle_import_library, inputs=import_lib_file, outputs=[*_library_refresh_outputs()[0:7], import_lib_file, lib_status], **GPU_QUEUE)
        merge_btn.click(fn=lambda f: handle_import_library(f), inputs=import_lib_file, outputs=[*_library_refresh_outputs()[0:7], import_lib_file, lib_status], **GPU_QUEUE)
        refresh_library_btn.click(fn=lambda: _library_refresh_outputs(), outputs=[*_library_refresh_outputs()[0:7], lib_status], **GPU_QUEUE)
        apply_token_btn.click(fn=apply_civitai_tokens, inputs=[civitai_token_in, civitai_red_token_in], outputs=[sys_status, sys_msg, live_log_box])
        preload_face_btn.click(fn=preload_ip_adapter, inputs=["face", ckpt_dd, use_offload, use_vae_fp16_fix], outputs=[sys_status, sys_msg, live_log_box], **GPU_QUEUE)
        preload_plus_btn.click(fn=preload_ip_adapter, inputs=["plus", ckpt_dd, use_offload, use_vae_fp16_fix], outputs=[sys_status, sys_msg, live_log_box], **GPU_QUEUE)
        drive_toggle.change(fn=lambda en: ENGINE.set_drive_mode(en), inputs=drive_toggle, outputs=sys_msg, **GPU_QUEUE)
        refresh_sys_btn.click(fn=lambda: ENGINE.get_status_text(), outputs=sys_status)
        clear_vram_btn.click(fn=lambda: (ENGINE.unload_all(), ENGINE.get_status_text()), outputs=[sys_status, sys_msg], **GPU_QUEUE)
        clear_disk_btn.click(fn=clear_disk_cache, outputs=sys_msg)

    return demo