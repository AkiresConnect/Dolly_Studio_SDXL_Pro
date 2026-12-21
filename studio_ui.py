"""Interface Gradio principal V5.4 — Otimizada: Criar Imagem, Gerador de Vídeo, Editar, Biblioteca Unificada (Pré-Download + Catálogo) e Abas Arquivadas leves."""
from functools import partial
from pathlib import Path
import hashlib
import shutil
from html import escape
import os
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
from PIL import Image

from studio_civitai import IMAGE_BASES, base_for, version_words
from studio_core import (
    ACCEL_CHOICES,
    LORA_CACHE_DIR, DRIVE_OUTPUT_DIR,
    ENGINE,
    PERSIST_WEIGHTS,
    QUALITY_PROFILE_CHOICES,
    RESOLUTION_CHOICES,
    SAMPLER_CHOICES,
    cached_checkpoint,
    cached_lora_file,
    clear_disk_cache,
    clear_ui_logs,
    create_batch_zip,
    download_checkpoint,
    download_lora_asset,
    estimate_prompt_tokens,
    get_recent_logs,
    stop_job,
)
from studio_download import DOWNLOADS, check_hub_access
from studio_library import (
    CHECKPOINT_FAMILIES,
    DEFAULT_CHECKPOINT_ID,
    LIBRARY,
    LORA_FAMILY_CHOICES,
    LORA_GROUP_CHOICES,
    LORA_SCOPE_CHOICES,
)
from studio_pipelines import (
    ENGINE as PIPE_ENGINE,
    build_preview_prompt,
    preload_creation,
    profile_summary,
    resolve_mix,
    run_edit_inpaint,
    run_ip_adapter_generation,
    run_multi_subject_composer,
    run_txt2img,
    token_summary,
)
from studio_presets import (
    CAMERA_PRESETS,
    ENVIRONMENT_PRESETS,
    LIGHTING_PRESETS,
    STYLE_PRESETS,
    build_tech_string_from_assistants,
)
from studio_storage import MIX_DEFAULTS, RECIPE_FIELDS
from studio_video_core import VIDEO_ENGINE, cached_video_model, download_video_model
from studio_video_library import (
    VIDEO_LORA_FAMILY_CHOICES,
    VIDEO_LORA_SCOPE_CHOICES,
    cached_video_lora,
    choices as video_choices,
    download_video_lora_asset,
    forget as forget_video_lora,
    get_all_video_lora_groups,
    get_video_lora_edit_fields,
    get_video_target_model_choices,
    import_video_lora,
)
from studio_video_models import VIDEO_MODELS, VideoModelFamily
from studio_video_ui import build_video
from studio_wildcards import WILDCARD_MANAGER, expand_wildcards, insert_wildcard_buttons

GPU_QUEUE = {"concurrency_id": "studio_engine", "concurrency_limit": 1}


# ============================================================
# CENTRAL UNIFICADA DE PRÉ-DOWNLOAD (IMAGEM + VÍDEO + AMBOS)
# ============================================================

TRANSFER_SCOPE_CHOICES = [
    ("Tudo", "all"),
    ("Imagem", "image"),
    ("Vídeo", "video"),
    ("Compartilhados", "both"),
    ("Modelos", "models"),
    ("LoRAs", "loras"),
]


def _collect_transfer_catalog(scope_filter: str = "all") -> List[Dict[str, Any]]:
    """Coleta todos os ativos pré-baixáveis (Modelos e LoRAs de Imagem, Vídeo e Ambos)."""
    items: List[Dict[str, Any]] = []

    # 1. Modelos de Imagem
    if scope_filter in ("all", "image", "models"):
        for ckpt in LIBRARY.checkpoints:
            cid = ckpt["id"]
            src = ckpt["source"]
            fam = ckpt.get("family", "Pony")
            arch = ckpt.get("arch", "")
            short_name = ckpt["name"].split(" (")[0] if ckpt.get("builtin") else ckpt["name"]
            in_gpu = PIPE_ENGINE.pipe is not None and PIPE_ENGINE.model_id == src
            in_disk = cached_checkpoint(src, arch=arch)
            items.append(
                dict(
                    token=f"img_ckpt::{cid}",
                    job_key=src,
                    badge="Modelo Img",
                    family=fam,
                    name=short_name,
                    in_gpu=in_gpu,
                    in_disk=in_disk,
                    can_download=True,
                    callback=partial(
                        download_checkpoint,
                        src,
                        ENGINE.civitai_token,
                        ENGINE.civitai_red_token,
                        arch,
                        fam,
                    ),
                )
            )

    # 2. Modelos de Vídeo (Foco: Wan 2.2 & MiniMax H3 + LTX 2.0 + Hunyuan)
    if scope_filter in ("all", "video", "models"):
        for vkey, spec in VIDEO_MODELS.items():
            in_gpu = VIDEO_ENGINE.pipe is not None and VIDEO_ENGINE.model_key == vkey
            in_disk = cached_video_model(vkey)
            items.append(
                dict(
                    token=f"vid_model::{vkey}",
                    job_key=spec.repo_id,
                    badge="Modelo Vídeo",
                    family=spec.family.value,
                    name=spec.display_name,
                    in_gpu=in_gpu,
                    in_disk=in_disk,
                    can_download=True,
                    callback=partial(download_video_model, vkey),
                )
            )

    # 3. LoRAs de Imagem (e Ambos)
    for lr in LIBRARY.loras:
        lr_scope = lr.get("scope", "image")
        include = (
            scope_filter in ("all", "loras", "image")
            or (scope_filter == "both" and lr_scope == "both")
            or (scope_filter == "video" and lr_scope == "both")
        )
        if not include:
            continue
        src = lr["source"]
        fam = lr.get("family", "Pony")
        grp = lr.get("group", "Geral")
        in_disk = cached_lora_file(src)
        items.append(
            dict(
                token=f"img_lora::{lr['id']}",
                job_key=f"lora_img::{src}",
                badge="LoRA Ambos" if lr_scope == "both" else "LoRA Img",
                family=f"{fam} · {grp}",
                name=lr["name"],
                in_gpu=False,
                in_disk=in_disk,
                can_download=src.startswith("http") or os.path.isfile(src),
                callback=partial(download_lora_asset, src, ENGINE.civitai_token, ENGINE.civitai_red_token),
            )
        )

    # 4. LoRAs de Vídeo (e Ambos)
    for vname, row in LIBRARY.video_loras.items():
        v_scope = "both" if row.get("type") == "both" else "video"
        include = (
            scope_filter in ("all", "loras", "video")
            or (scope_filter == "both" and v_scope == "both")
            or (scope_filter == "image" and v_scope == "both")
        )
        if not include:
            continue
        fam = row.get("model", "Wan 2.2")
        grp = row.get("group", "Geral")
        in_disk = cached_video_lora(vname)
        has_url = (row.get("source") or "").startswith("http")
        items.append(
            dict(
                token=f"vid_lora::{vname}",
                job_key=f"lora_vid::{vname}",
                badge="LoRA Ambos" if v_scope == "both" else "LoRA Vídeo",
                family=f"{fam} · {grp}",
                name=vname,
                in_gpu=False,
                in_disk=in_disk,
                can_download=in_disk or has_url,
                callback=partial(download_video_lora_asset, vname),
            )
        )

    return items


def get_transfer_dropdown_choices(scope_filter: str = "all") -> List[Tuple[str, str]]:
    catalog = _collect_transfer_catalog(scope_filter)
    choices: List[Tuple[str, str]] = []
    for entry in catalog:
        status_tag = " [Em disco]" if entry["in_disk"] else ""
        label = f"[{entry['badge']} · {entry['family']}] {entry['name']}{status_tag}"
        choices.append((label, entry["token"]))
    return choices


def transfer_display(scope_filter: str = "all") -> str:
    snapshot = DOWNLOADS.snapshot()
    catalog = _collect_transfer_catalog(scope_filter)
    if not catalog:
        return (
            '<div class="transfer-list"><div><b>Nenhum item neste filtro</b>'
            "<span>—</span><small>Cadastre LoRAs ou altere o filtro acima.</small></div></div>"
        )

    rows = []
    for item in catalog:
        jkey = item["job_key"]
        state, detail, elapsed = snapshot.get(jkey, ("", "", 0))
        if not state or state == "Disponível":
            if item["in_gpu"]:
                state = "🟢 Na GPU"
            elif state == "Disponível" and DOWNLOADS.busy():
                state = "💾 Disponível"
            elif item["in_disk"]:
                state = "💾 Em disco"
            else:
                state, detail, elapsed = "☁️ Não baixado", "", 0
        if elapsed:
            detail = f"{detail} · {elapsed // 60:02d}:{elapsed % 60:02d}"
        rows.append(
            f'<div><b><code class="cat-pill">{escape(item["badge"])}</code> {escape(item["name"])} '
            f'<small style="opacity:.7">[{escape(item["family"])}]</small></b>'
            f"<span>{escape(state)}</span>"
            f"<small>{escape(detail)}</small></div>"
        )
    return '<div class="transfer-list">' + "".join(rows) + "</div>"


def transfer_tick(scope_filter: str = "all"):
    running = DOWNLOADS.busy()
    return transfer_display(scope_filter), gr.update(active=running)


def _resolve_transfer_token(token: str, index_by_token: dict) -> Optional[Dict[str, Any]]:
    if token in index_by_token:
        return index_by_token[token]
    # Retrocompatibilidade caso um ID puro de checkpoint seja passado
    alt = f"img_ckpt::{token}"
    return index_by_token.get(alt)


def transfer_action(tokens, scope_filter: str = "all", cancel: bool = False):
    if not tokens:
        raise gr.Error("Selecione pelo menos um Modelo ou LoRA na lista.")
    all_items = {it["token"]: it for it in _collect_transfer_catalog("all")}
    queued_any = False
    for tok in tokens:
        item = _resolve_transfer_token(tok, all_items)
        if not item:
            continue
        jkey = item["job_key"]
        if cancel:
            DOWNLOADS.cancel(jkey)
        else:
            if item["in_disk"] or not item["can_download"]:
                continue
            DOWNLOADS.enqueue(jkey, f"{item['badge']}: {item['name']}", item["callback"])
            queued_any = True
    if not cancel and not queued_any:
        gr.Info("Os itens selecionados já estão locais ou não possuem URL pendente.")
    return transfer_tick(scope_filter)


def transfer_enqueue_pending(scope_filter: str = "all"):
    catalog = _collect_transfer_catalog(scope_filter)
    pending = [it for it in catalog if not it["in_disk"] and it["can_download"]]
    if not pending:
        gr.Info("Todos os itens baixáveis deste filtro já estão em disco!")
        return transfer_tick(scope_filter)
    for item in pending:
        DOWNLOADS.enqueue(item["job_key"], f"{item['badge']}: {item['name']}", item["callback"])
    gr.Info(f"{len(pending)} item(ns) adicionados à fila de pré-download em segundo plano.")
    return transfer_tick(scope_filter)


def transfer_panel(tab, prefix: str):
    target = "Google Drive" if PERSIST_WEIGHTS else "disco local da sessão (Colab)"
    gr.Markdown(
        f"Destino dos downloads · **{target}**\n"
        "O download usa disco. Para carregar o modelo na memória, abra a aba Vídeo."
    )
    scope_radio = gr.Radio(
        choices=TRANSFER_SCOPE_CHOICES,
        value="all",
        label="Mostrar",
    )
    with gr.Row():
        selection = gr.Dropdown(
            get_transfer_dropdown_choices("all"),
            value=[],
            multiselect=True,
            label="Modelos e LoRAs disponíveis",
            elem_id=f"{prefix}-pick",
            scale=5,
            min_width=240,
        )
    with gr.Row():
        enqueue = gr.Button(
            "⬇️ Baixar seleção", variant="primary", min_width=155, elem_id=f"{prefix}-download"
        )
        enqueue_all_pending = gr.Button("Baixar todos do filtro", min_width=185)
        stop = gr.Button("Cancelar seleção", min_width=110)
        stop_all = gr.Button("Parar toda a fila", min_width=120)
        refresh = gr.Button("🔄 Atualizar", min_width=100)

    listing = gr.HTML(transfer_display("all"), elem_id=f"{prefix}-status")
    timer = gr.Timer(1.5, active=False)

    def refresh_choices(ids, scope):
        eff_scope = scope or "all"
        options = get_transfer_dropdown_choices(eff_scope)
        valid = {k for _, k in options}
        return gr.update(choices=options, value=[k for k in (ids or []) if k in valid]), *transfer_tick(eff_scope)

    def reset_choices(scope="all"):
        eff_scope = scope or "all"
        return gr.update(choices=get_transfer_dropdown_choices(eff_scope), value=[]), *transfer_tick(eff_scope)

    options = dict(queue=False, show_progress="hidden")
    outputs = [listing, timer]
    tab.select(fn=refresh_choices, inputs=[selection, scope_radio], outputs=[selection, *outputs], **options)
    scope_radio.change(fn=reset_choices, inputs=scope_radio, outputs=[selection, *outputs], **options)
    refresh.click(fn=refresh_choices, inputs=[selection, scope_radio], outputs=[selection, *outputs], **options)
    enqueue.click(fn=transfer_action, inputs=[selection, scope_radio], outputs=outputs, **options)
    enqueue_all_pending.click(fn=transfer_enqueue_pending, inputs=scope_radio, outputs=outputs, **options)
    stop.click(fn=lambda ids, sc: transfer_action(ids, sc, True), inputs=[selection, scope_radio], outputs=outputs, **options)
    stop_all.click(lambda scope: DOWNLOADS.cancel_all() or transfer_tick(scope), scope_radio, outputs, **options)
    timer.tick(fn=transfer_tick, inputs=scope_radio, outputs=outputs, **options)
    return refresh_choices, [selection, scope_radio], [selection, *outputs]


# ============================================================
# HELPERS UI — IMAGEM & BIBLIOTECA
# ============================================================

def mix_label(*ids):
    count = sum(bool(lid and lid != "none") for lid in ids)
    return gr.update(label=f"LoRAs simultâneos · {count}/4")


def filter_image_checkpoints(family_filter: str, current_ckpt: str):
    choices = LIBRARY.get_checkpoint_choices(family_filter or "Todos")
    valid = {cid for _, cid in choices}
    new_val = current_ckpt if current_ckpt in valid else (choices[0][1] if choices else DEFAULT_CHECKPOINT_ID)
    return gr.update(choices=choices, value=new_val)


def filter_image_loras(group_filter: str, family_filter: str, *current_ids):
    choices = LIBRARY.get_lora_choices(family_filter=family_filter or "Todos", group_filter=group_filter or "Todos")
    valid = {lid for _, lid in choices}
    known = {key: label for label, key in LIBRARY.get_lora_choices()}
    return tuple(
        gr.update(choices=choices + ([(known[lid], lid)] if lid in known and lid not in valid else []),
                  value=lid if lid in known else "none") for lid in current_ids
    )


def recipe_choices():
    return gr.update(choices=sorted(LIBRARY.recipes), value=None)


def store_creation(name, *values):
    name = (name or "").strip()
    try:
        LIBRARY.get_checkpoint(values[0])
        if not any(v and v != "none" for v in values[len(RECIPE_FIELDS) :: 3]):
            values = values[: len(RECIPE_FIELDS)]
        resolve_mix(values[1], values[len(RECIPE_FIELDS) :])
        LIBRARY.save_recipe(name, values)
        return (
            gr.update(choices=sorted(LIBRARY.recipes), value=name),
            f"Salvo em {name}. {LIBRARY.sync_status}",
            gr.update(value=LIBRARY.export_backup_zip()),
            LIBRARY.summary_html(),
        )
    except Exception as exc:
        return gr.update(), f"Falha ao salvar. {exc}", gr.update(), gr.update()


def restore_creation(name):
    if not name or name not in LIBRARY.recipes:
        raise gr.Error("Selecione uma configuração salva.")
    try:
        r = dict(LIBRARY.recipes[name])
        r["ckpt_id"] = LIBRARY.resolve_checkpoint_id(r["ckpt_id"])
        LIBRARY.get_checkpoint(r["ckpt_id"])
        _, hint, compat = on_model_or_lora_change(r["ckpt_id"], r["lora_id"])
        extras = [r.get(k, d) for k, d in MIX_DEFAULTS.items()]
        resolve_mix(r["lora_id"], extras)
        return (
            *[r[k] for k in RECIPE_FIELDS],
            *extras,
            name,
            hint,
            compat,
            f"Carregado {name}. Seed -1 sorteia novo lote.",
            gr.update(value=None),
        )
    except (KeyError, ValueError) as exc:
        raise gr.Error(f"Confira a configuração e modelos disponíveis. {exc}")


def count_edited(ckpt_id, pos, neg):
    ckpt = LIBRARY.get_checkpoint(ckpt_id)
    pipe = PIPE_ENGINE.pipe if PIPE_ENGINE.model_id == ckpt["source"] else None
    return token_summary(estimate_prompt_tokens(pipe, pos, neg))


def on_model_or_lora_change(ckpt_id: str, lora_id: str):
    compat_md = LIBRARY.get_compatibility_markdown(ckpt_id, lora_id)
    lr = LIBRARY.get_lora(lora_id)
    if not lr:
        return 0.85, "*Nenhum LoRA ativo.*", compat_md
    trig = lr["trigger_words"] or "Sem trigger words."
    grp = f" · Grupo `{lr.get('group', 'Geral')}`" if lr.get("group") else ""
    base_txt = f" | Treinado em: `{lr['base_hint']}`" if lr.get("base_hint") else ""
    return lr["default_weight"], f"**Triggers:** `{trig}`{grp}{base_txt}", compat_md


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
    if not batch_meta or evt.index >= len(batch_meta):
        return "", -1
    item = batch_meta[evt.index]
    return item.get("path", ""), item.get("seed", -1)


def send_selected_to_editor(path: str):
    if not path or not os.path.exists(path):
        return gr.update(), "Selecione uma imagem na galeria."
    img = Image.open(path).convert("RGB")
    return img, f"Imagem enviada para Editar: {os.path.basename(path)}"


def export_zip(batch_meta):
    if not batch_meta:
        return None, "Nenhuma imagem no lote."
    paths = [m["path"] for m in batch_meta if "path" in m]
    zpath = create_batch_zip(paths, PIPE_ENGINE.output_dir)
    if not zpath:
        return None, "Arquivos não encontrados."
    return zpath, f"ZIP pronto ({len(paths)} imagens + metadados)."


def _library_refresh_outputs(select_ckpt=None, select_lora=None, select_pos_preset=None):
    ckpt_choices = LIBRARY.get_checkpoint_choices()
    rem_ckpt_choices = LIBRARY.get_removable_checkpoint_choices()
    lora_choices = LIBRARY.get_lora_choices()
    rem_lora_choices = LIBRARY.get_removable_lora_choices()
    pos_names = LIBRARY.get_positive_preset_names()
    ckpt_upd = gr.update(choices=ckpt_choices, value=select_ckpt) if select_ckpt else gr.update(choices=ckpt_choices)
    rem_ckpt_upd = gr.update(
        choices=rem_ckpt_choices, value=rem_ckpt_choices[0][1] if rem_ckpt_choices else None
    )
    lora_upd = gr.update(choices=lora_choices, value=select_lora) if select_lora else gr.update(choices=lora_choices)
    rem_lora_upd = gr.update(
        choices=rem_lora_choices, value=rem_lora_choices[0][1] if rem_lora_choices else None
    )
    pos_upd = (
        gr.update(choices=pos_names, value=select_pos_preset)
        if select_pos_preset
        else gr.update(choices=pos_names)
    )
    backup_upd = gr.update(value=LIBRARY.export_backup_zip())
    return ckpt_upd, rem_ckpt_upd, lora_upd, rem_lora_upd, pos_upd, backup_upd, LIBRARY.summary_html()


def handle_add_checkpoint(name, source, family, validate_now, cur_lora_id, component_repo="", upload=None):
    try:
        if upload:
            if (source or "").strip():
                raise ValueError("Informe o link ou o arquivo, uma origem por vez.")
            from studio_civitai import store_upload
            source = store_upload(upload)
            validate_now = True
            name = name or Path(upload).stem
        new_id, msg = LIBRARY.add_checkpoint(
            name, source, family, validate_now, ENGINE.civitai_token, ENGINE.civitai_red_token, component_repo
        )
        compat = LIBRARY.get_compatibility_markdown(new_id, cur_lora_id)
        return (*_library_refresh_outputs(select_ckpt=new_id), compat, "", "", msg)
    except Exception as exc:
        return (gr.update(),) * 6 + (LIBRARY.summary_html(), gr.update(), name, source, f"ERRO: {exc}")


def handle_add_lora(name, source, weight, triggers, family_override, validate_now, cur_ckpt_id, group="Geral", scope="image", upload=None):
    try:
        if upload:
            if (source or "").strip():
                raise ValueError("Escolha apenas uma origem, link ou arquivo.")
            path = Path(upload)
            if path.suffix.lower() != ".safetensors":
                raise ValueError("Selecione um arquivo .safetensors.")
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            folder = Path(DRIVE_OUTPUT_DIR, "pesos", "loras") if PERSIST_WEIGHTS else Path(LORA_CACHE_DIR)
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / (digest + ".safetensors")
            if not target.exists():
                part = target.with_suffix(".part")
                shutil.copyfile(path, part)
                part.replace(target)
            source = str(target)
            name = name or path.stem
            validate_now = True
        new_id, msg = LIBRARY.add_lora(
            name,
            source,
            float(weight),
            triggers,
            family_override,
            validate_now,
            ENGINE.civitai_token,
            ENGINE.civitai_red_token,
            group=group or "Geral",
            scope=scope or "image",
        )
        lr = LIBRARY.get_lora(new_id)
        trig_hint = f"**Triggers:** `{lr['trigger_words'] or 'Nenhuma'}`" if lr else "*Nenhum LoRA.*"
        compat = LIBRARY.get_compatibility_markdown(cur_ckpt_id, new_id)
        return (*_library_refresh_outputs(select_lora=new_id), float(weight), trig_hint, compat, "", "", "", msg)
    except Exception as exc:
        return (gr.update(),) * 6 + (LIBRARY.summary_html(),) + (gr.update(),) * 3 + (name, source, triggers, f"ERRO: {exc}")


def edit_fields(lid):
    """Retorna tupla de 6 campos compatível com testes e API."""
    item = LIBRARY.get_lora(lid)
    if not item:
        return "", "", "", "Não identificada", "", 0.85
    return (
        item["name"],
        item["source"],
        item.get("base_hint", ""),
        item["family"] if item.get("manual_family") else LORA_FAMILY_CHOICES[0],
        item["trigger_words"],
        item["default_weight"],
    )


def edit_fields_ui(lid):
    base6 = edit_fields(lid)
    item = LIBRARY.get_lora(lid)
    if not item:
        return (*base6, "Geral", "image")
    return (*base6, item.get("group", "Geral"), item.get("scope", "image"))


def update_lora(lid, name, source, base, family, triggers, weight, ckpt, active, group=None, scope=None):
    try:
        LIBRARY.edit_lora(lid, name, source, base, family, triggers, weight, group=group, scope=scope)
    except (TypeError, ValueError, OSError) as exc:
        raise gr.Error(str(exc))
    _, hint, compat = on_model_or_lora_change(ckpt, active)
    return (
        *_library_refresh_outputs(),
        weight if active == lid else gr.update(),
        hint,
        compat,
        f"{name} atualizado. {LIBRARY.sync_status}",
    )


def extra_hint(lid, ckpt):
    item = LIBRARY.get_lora(lid)
    if not item:
        return ""
    family = LIBRARY.get_checkpoint(ckpt)["family"]
    label = "Mesma família" if family == item["family"] else f"Treinado em {item['family']}"
    grp = f" · {item.get('group', 'Geral')}" if item.get("group") else ""
    return f"{label}{grp} · Triggers `{item['trigger_words'] or '—'}`"


def refresh_mix(editor, *ids):
    options = LIBRARY.get_lora_choices()
    valid = {k for _, k in options}
    return (
        gr.update(choices=options[1:], value=editor if editor in valid and editor != "none" else None),
        *(gr.update(choices=options, value=lid if lid in valid else "none") for lid in ids),
    )


def handle_reclassify_loras(cur_ckpt_id, cur_lora_id):
    msg = LIBRARY.reclassify_saved_loras(ENGINE.civitai_token, ENGINE.civitai_red_token)
    compat = LIBRARY.get_compatibility_markdown(cur_ckpt_id, cur_lora_id)
    return (*_library_refresh_outputs(select_ckpt=cur_ckpt_id, select_lora=cur_lora_id), compat, msg)


def handle_remove_checkpoint(ckpt_id, cur_lora_id):
    msg = LIBRARY.remove_checkpoint(ckpt_id)
    compat = LIBRARY.get_compatibility_markdown(DEFAULT_CHECKPOINT_ID, cur_lora_id)
    return (*_library_refresh_outputs(select_ckpt=DEFAULT_CHECKPOINT_ID), compat, msg)


def handle_remove_lora(lora_id, cur_ckpt_id):
    msg = LIBRARY.remove_lora(lora_id)
    compat = LIBRARY.get_compatibility_markdown(cur_ckpt_id, "none")
    return (*_library_refresh_outputs(select_lora="none"), 0.85, "*Nenhum LoRA.*", compat, msg)


def handle_save_positive_preset(preset_name, preset_text):
    try:
        msg = LIBRARY.save_positive_preset(preset_name, preset_text)
        return (*_library_refresh_outputs(select_pos_preset=preset_name.strip()), "", msg)
    except Exception as exc:
        return (gr.update(),) * 6 + (LIBRARY.summary_html(), preset_name, f"ERRO: {exc}")


def handle_import_library(file_obj):
    if file_obj is None:
        return (gr.update(),) * 6 + (LIBRARY.summary_html(), gr.update(), "Selecione arquivo .zip ou .json.")
    try:
        fpath = file_obj.name if hasattr(file_obj, "name") else str(file_obj)
        msg = LIBRARY.import_backup_file(fpath)
        return (*_library_refresh_outputs(), gr.update(value=None), msg)
    except Exception as exc:
        return (gr.update(),) * 6 + (LIBRARY.summary_html(), gr.update(), f"ERRO: {exc}")


# ---------- Helpers de Catálogo / Edição de LoRA de Vídeo na Aba Biblioteca ----------

def library_video_fields(key):
    fields = list(get_video_lora_edit_fields(key))
    fields[3] = gr.update(choices=get_video_target_model_choices(fields[2]), value=fields[3])
    return tuple(fields)


def _filter_video_lora_dropdown(fam_filter: str, grp_filter: str, selected_key: Optional[str] = None):
    fam = None if (not fam_filter or fam_filter == "Todas") else fam_filter
    grp = None if (not grp_filter or grp_filter == "Todos") else grp_filter
    matched = video_choices(model=fam, group=grp)
    val = selected_key if (selected_key and selected_key in matched) else (matched[0] if matched else None)
    return gr.update(choices=matched, value=val)


def handle_save_video_lora_edit(
    old_key: str,
    new_name: str,
    source: str,
    family: str,
    model_target: str,
    group: str,
    mode: str,
    triggers: str,
    weight: float,
    scope: str,
    notes: str,
    fam_filter: str,
    grp_filter: str,
):
    saved_key = LIBRARY.edit_video_lora(
        old_key=old_key,
        new_name=new_name,
        source=source,
        family=family,
        model_target=model_target,
        group=group,
        mode=mode,
        triggers=triggers,
        default_weight=weight,
        scope=scope,
        notes=notes,
    )
    all_grps = get_all_video_lora_groups()
    dd_upd = _filter_video_lora_dropdown(fam_filter, grp_filter, selected_key=saved_key)
    return (
        dd_upd,
        gr.update(choices=["Todos", *all_grps], value=grp_filter if grp_filter in ["Todos", *all_grps] else "Todos"),
        gr.update(choices=all_grps, value=group),
        gr.update(value=LIBRARY.export_backup_zip()),
        LIBRARY.summary_html(),
        f"✅ LoRA de vídeo **'{saved_key}'** catalogado e atualizado (`{family}` · `{group}` · `{mode}`).",
    )


def handle_enqueue_single_video_lora(key: Optional[str]):
    if not key or key not in LIBRARY.video_loras:
        raise gr.Error("Selecione um LoRA de vídeo cadastrado.")
    if cached_video_lora(key):
        return f"💾 **'{key}'** já está baixado e validado em disco."
    row = LIBRARY.video_loras[key]
    if not (row.get("source") or "").startswith("http"):
        raise gr.Error(f"'{key}' não possui URL HTTPS para download.")
    DOWNLOADS.enqueue(f"lora_vid::{key}", f"LoRA Vídeo: {key}", partial(download_video_lora_asset, key))
    return f"⬇️ **'{key}'** enviado para a fila da Central de Pré-Download em segundo plano!"


def apply_civitai_tokens(token_com: str, token_red: str):
    msgs = []
    if token_com and token_com.strip():
        msgs.append(ENGINE.set_civitai_token(token_com))
    if token_red and token_red.strip():
        msgs.append(ENGINE.set_civitai_red_token(token_red))
    return ENGINE.get_status_text(), " | ".join(msgs) or "Chaves mantidas.", get_recent_logs()


def preload_ip_adapter(mode: str, ckpt_id: str, use_offload: bool, use_vae_fp16_fix: bool):
    ckpt = LIBRARY.get_checkpoint(ckpt_id)
    if ckpt.get("arch") == "dit":
        ckpt = LIBRARY.get_checkpoint(DEFAULT_CHECKPOINT_ID)
    PIPE_ENGINE.ensure_base_model(
        ckpt["source"], bool(use_offload), use_vae_fp16_fix=bool(use_vae_fp16_fix), family=ckpt["family"]
    )
    PIPE_ENGINE.ensure_ip_adapter(mode, 0.65)
    return ENGINE.get_status_text(), f"IP-Adapter ({mode}) pronto.", get_recent_logs()


# ============================================================
# BUILD UI PRINCIPAL V5.4 (Compatível com Gradio 6.x)
# ============================================================

def get_civitai_triggers(url, current):
    try:
        words, base = version_words(url, ENGINE.civitai_token, ENGINE.civitai_red_token)
    except Exception:
        gr.Warning("Não foi possível consultar essa versão. Confira o link do Civitai e a chave em Sistema.")
        return gr.skip()
    gr.Info(f"Base informada pelo Civitai: {base or 'não especificada'}. " +
            ("Confira os gatilhos antes de salvar." if words else "Sem palavras de ativação publicadas."))
    return ", ".join(dict.fromkeys(w.strip() for w in ((current or "") + "," + words).split(",") if w.strip()))


def test_image_access(key):
    item = LIBRARY.get_checkpoint(key)
    source = item["source"]
    if item.get("arch") == "dit" and (source.startswith("http") or source.endswith(".safetensors")):
        base = base_for(item["family"], item.get("component_repo"))
        if not cached_checkpoint(base, arch="dit"):
            try:
                return "Componentes auxiliares · " + check_hub_access(base) + ". Valide o arquivo separado na Biblioteca."
            except ValueError as exc:
                return str(exc)
    if cached_checkpoint(source, arch=item.get("arch", "")):
        return "Modelo disponível no disco."
    if source.startswith("http") or os.path.isabs(source):
        return "Verifique o link ou o arquivo na Biblioteca."
    try:
        return check_hub_access(source)
    except ValueError as exc:
        return str(exc)


def apply_hf_token(token):
    token = (token or "").strip()
    if not token:
        return "", "Informe um token de leitura."
    try:
        from huggingface_hub import HfApi
        HfApi().whoami(token=token)
    except Exception:
        return "", "Não foi possível validar o token. Confira a conexão e a chave."
    os.environ["HF_TOKEN"] = token
    return "", "Hugging Face autenticado nesta sessão. Verifique a permissão do modelo na aba Criar."


def build_ui() -> gr.Blocks:
    default_pos_name = "Vazio (100% Manual)"
    default_pos_text = LIBRARY.positive_presets.get(default_pos_name, "")
    initial_compat = LIBRARY.get_compatibility_markdown(DEFAULT_CHECKPOINT_ID, "none")
    initial_backup_zip = LIBRARY.export_backup_zip()
    offload_label = (
        "Economizar VRAM (CPU Offload — automático p/ T4/≤16GB)"
        if ENGINE.recommended_offload
        else "Economizar VRAM (CPU Offload — opcional na L4/A100 24GB+)"
    )

    with gr.Blocks(title="Dolly Studio 5.4", fill_width=True) as demo:
        gr.HTML(
            f'<div class="dolly-head"><b>Dolly <span>Studio</span></b>'
            f'<small>5.4 &nbsp; · &nbsp; {escape(ENGINE.gpu_name)}'
            f'{" · %.0f GB" % ENGINE.vram_gb if ENGINE.vram_gb else ""}</small></div>'
        )

        batch_state = gr.State([])
        selected_path_state = gr.State("")

        with gr.Tabs() as tabs:
            # ==================== ABA 1: CRIAR IMAGEM ====================
            with gr.Tab("Criar", id="create"):
                with gr.Row(elem_id="workspace", equal_height=False):
                    with gr.Column(scale=5, min_width=350, elem_id="controls"):
                        with gr.Row():
                            img_family_filter = gr.Dropdown(
                                choices=["Todos", "SDXL / Pony", "Modernos (DiT)", *CHECKPOINT_FAMILIES],
                                value="Todos",
                                label="Arquitetura / Família",
                                scale=2,
                                min_width=130,
                            )
                            ckpt_dd = gr.Dropdown(
                                choices=LIBRARY.get_checkpoint_choices(),
                                value=DEFAULT_CHECKPOINT_ID,
                                label="Modelo de Imagem (Padrão: Pony V6 XL)",
                                min_width=180,
                                scale=4,
                            )
                            preload_btn = gr.Button(
                                "Pré-carregar na GPU", size="sm", scale=0, min_width=145, elem_id="preload"
                            )

                            access_btn = gr.Button("Verificar acesso", size="sm", scale=0)
                        access_status = gr.Markdown("")
                        access_btn.click(test_image_access, ckpt_dd, access_status, queue=False)
                        ckpt_dd.change(lambda k: "Krea 2 exige autorização da conta e HF_TOKEN. Use Verificar acesso." if k == "krea_2_turbo" else "", ckpt_dd, access_status, queue=False)

                        with gr.Accordion("LoRAs simultâneos · 0/4", open=False, elem_id="lora-panel") as lora_panel:
                            with gr.Row():
                                lora_grp_filter = gr.Dropdown(
                                    choices=["Todos", *LORA_GROUP_CHOICES],
                                    value="Todos",
                                    label="Filtrar Grupo",
                                    scale=1,
                                    min_width=130,
                                )
                                lora_fam_filter = gr.Dropdown(
                                    choices=["Todos", *CHECKPOINT_FAMILIES],
                                    value="Todos",
                                    label="Filtrar Família",
                                    scale=1,
                                    min_width=130,
                                )
                            mix_fields, mix_ids, mix_hints = [], [], []
                            for number in range(1, 5):
                                with gr.Row():
                                    selector = gr.Dropdown(
                                        choices=LIBRARY.get_lora_choices(),
                                        value="none",
                                        label=f"LoRA {number}",
                                        elem_id="primary-lora" if number == 1 else f"extra-{number}",
                                        min_width=145,
                                        scale=3,
                                    )
                                    weight = gr.Slider(
                                        0.1, 1.5, value=0.85, step=0.05, label="Peso", min_width=110, scale=2
                                    )
                                    trigger = gr.Checkbox(value=True, label="Triggers", min_width=84)
                                hint = gr.Markdown("")
                                if number == 1:
                                    lora_dd, lora_weight_slider, auto_triggers = selector, weight, trigger
                                    lora_hint_md = hint
                                    compat_banner_md = gr.Markdown(initial_compat)
                                else:
                                    mix_fields.extend([selector, weight, trigger])
                                    mix_ids.append(selector)
                                    mix_hints.append(hint)
                            compare_lora = gr.Checkbox(
                                value=False, label="Comparar pesos LoRA 1 · 0,4 / 0,7 / 1,0"
                            )

                        character_prompt = gr.Textbox(
                            label="Prompt (suporta __wildcards__ e PT→EN)",
                            lines=5,
                            max_lines=12,
                            value="A young adult woman posing alone in her bedroom, relaxed expression, casual outfit, soft natural light from the window, realistic photography, detailed background.",
                            placeholder="Descreva a imagem que você quer criar…",
                            elem_id="mainprompt",
                        )

                        with gr.Row():
                            quality_profile = gr.Dropdown(
                                QUALITY_PROFILE_CHOICES, value="balanced", label="Qualidade", min_width=120
                            )
                            res_choice = gr.Dropdown(
                                RESOLUTION_CHOICES, value="sq_1024", label="Formato", min_width=138
                            )
                            num_images = gr.Number(
                                value=1, minimum=1, maximum=16, precision=0, label="Imagens", min_width=82, scale=0
                            )

                        with gr.Row(elem_id="create-actions"):
                            gen_btn = gr.Button("Gerar imagem", variant="primary", scale=4, min_width=160)
                            stop_btn = gr.Button("Parar", scale=1, min_width=70)

                        with gr.Accordion("Cena, estilo, tradução e wildcards", open=False):
                            with gr.Row():
                                expand_img_wc_btn = gr.Button("🎲 Expandir Wildcards no Prompt", size="sm")
                            expand_img_wc_btn.click(
                                lambda p: expand_wildcards(p or "", WILDCARD_MANAGER),
                                character_prompt,
                                character_prompt,
                                queue=False,
                            )
                            insert_wildcard_buttons(character_prompt, WILDCARD_MANAGER)

                            scene_action_prompt = gr.Textbox(label="Ação", lines=2)
                            environment_prompt = gr.Textbox(label="Ambiente", lines=2)
                            with gr.Row():
                                translate_pt = gr.Dropdown(
                                    [("Automática", "auto"), ("Português", "pt"), ("Desligada", "off")],
                                    value="auto",
                                    label="Tradução",
                                    min_width=130,
                                )
                                pos_preset_dd = gr.Dropdown(
                                    choices=LIBRARY.get_positive_preset_names(),
                                    value=default_pos_name,
                                    label="Preset",
                                    min_width=130,
                                )
                            positive_tech_prompt = gr.Textbox(
                                label="Detalhes técnicos", lines=2, value=default_pos_text
                            )
                            with gr.Row():
                                style_assist = gr.Dropdown(
                                    list(STYLE_PRESETS),
                                    value="Livre (sem estilo extra)",
                                    label="Estilo",
                                    min_width=125,
                                )
                                camera_assist = gr.Dropdown(
                                    list(CAMERA_PRESETS), value="Livre", label="Lente", min_width=125
                                )
                            with gr.Row():
                                lighting_assist = gr.Dropdown(
                                    list(LIGHTING_PRESETS), value="Livre", label="Luz", min_width=125
                                )
                                env_assist = gr.Dropdown(
                                    list(ENVIRONMENT_PRESETS), value="Livre", label="Cenário", min_width=125
                                )
                            with gr.Row():
                                apply_assist_btn = gr.Button("Aplicar ao texto")
                                clear_tech_btn = gr.Button("Limpar detalhes")

                        with gr.Accordion("Parâmetros e seed", open=False) as advanced:
                            effective = gr.Markdown(
                                profile_summary("balanced", "none", "dpmpp_2m_karras", 28, 5.5, False)
                            )
                            with gr.Row():
                                seed_in = gr.Number(value=-1, precision=0, label="Seed (-1 sorteia)")
                                random_seed = gr.Button("Sortear no próximo lote")
                            with gr.Group(visible=False) as manual_panel:
                                create_accel = gr.Dropdown(ACCEL_CHOICES, value="none", label="Acelerador (SDXL)")
                                create_sampler = gr.Dropdown(
                                    SAMPLER_CHOICES, value="dpmpp_2m_karras", label="Sampler (SDXL)"
                                )
                                create_steps = gr.Slider(4, 50, value=28, step=1, label="Passos")
                                create_cfg = gr.Slider(0, 12, value=5.5, step=0.1, label="CFG")
                                manual_face_fix = gr.Checkbox(value=False, label="Refinar rostos (SDXL)")
                            face_strength = gr.Slider(
                                0.2, 0.6, value=0.38, step=0.02, label="Força do refino facial"
                            )
                            with gr.Group(visible=False) as size_panel:
                                custom_w = gr.Slider(512, 1536, value=1024, step=64, label="Largura")
                                custom_h = gr.Slider(512, 1536, value=1024, step=64, label="Altura")

                        with gr.Accordion("Prompt final e negativo", open=False):
                            preview_prompt_btn = gr.Button("Montar prévia")
                            token_info_md = gr.Markdown()
                            use_edited_final = gr.Checkbox(
                                value=False, label="Usar textos abaixo em vez do prompt principal"
                            )
                            edited_pos_prompt = gr.Textbox(label="Positivo", lines=4, interactive=True)
                            edited_neg_prompt = gr.Textbox(label="Negativo", lines=3, interactive=True)

                        with gr.Accordion("Testes salvos", open=False):
                            with gr.Row():
                                recipe_name = gr.Textbox(label="Nome", min_width=120)
                                save_recipe_btn = gr.Button("Salvar", min_width=90)
                            with gr.Row():
                                recipe_dd = gr.Dropdown(
                                    choices=sorted(LIBRARY.recipes), value=None, label="Configuração", min_width=120
                                )
                                load_recipe_btn = gr.Button("Carregar", min_width=90)
                            recipe_status = gr.Markdown(LIBRARY.sync_status)

                    with gr.Column(scale=7, min_width=320, elem_id="viewer"):
                        gallery = gr.Gallery(
                            show_label=False, columns=2, height=440, elem_id="results", interactive=False
                        )
                        status_box = gr.Textbox(
                            show_label=False,
                            lines=1,
                            max_lines=4,
                            interactive=False,
                            elem_id="job-status",
                            value="Pronto para criar",
                        )
                        with gr.Row():
                            send_video = gr.Button("Enviar para Vídeo", variant="secondary", size="sm", scale=2)
                            send_edit_btn = gr.Button("Editar imagem", size="sm", scale=1)
                        with gr.Accordion("Ações da galeria & Logs", open=False):
                            with gr.Row():
                                selected_seed_box = gr.Number(
                                    value=-1, precision=0, label="Seed selecionada", interactive=False
                                )
                                use_seed_btn = gr.Button("Fixar seed")
                                zip_btn = gr.Button("Preparar ZIP")
                            zip_file = gr.File(label="Baixar lote")
                            live_log_box = gr.Textbox(
                                label="Log de execução",
                                value="Aguardando eventos...",
                                lines=6,
                                max_lines=12,
                                interactive=False,
                                autoscroll=True,
                            )
                            with gr.Row():
                                refresh_log_btn = gr.Button("Atualizar Log", size="sm")
                                clear_log_btn = gr.Button("Limpar Log", size="sm")

            #Pré-declara componentes de Edição (render=False) para conexão cross-modal limpa com a Aba Vídeo
            edit_editor = gr.ImageEditor(
                type="pil", label="Imagem Base (pinte para Inpaint)", height=440, render=False
            )
            edit_gallery = gr.Gallery(label="Resultado", columns=1, height=520, render=False)
            edit_to_video = gr.Button("🎬 Animar Edição", render=False)

            # ==================== ABA 2: VÍDEO (Destaque V5.4) ====================
            with gr.Tab("Vídeo", id="video") as video_tab:
                build_video(
                    GPU_QUEUE,
                    tabs,
                    edit_editor,
                    send_video,
                    edit_to_video,
                    selected_path_state,
                    batch_state,
                    edit_gallery,
                    video_tab,
                )

            # ==================== ABA 3: EDITAR & INPAINT ====================
            with gr.Tab("Referência", id="reference"):
                gr.Markdown("Escolha um modelo SDXL ou Pony em **Criar**. Envie a referência e descreva a nova cena.")
                with gr.Row():
                    with gr.Column(scale=1):
                        ref_mode = gr.Radio(
                            choices=[
                                ("Rosto/Pessoa (Plus-Face)", "face"),
                                ("Carro/Objeto/Estilo (Plus)", "plus"),
                            ],
                            value="face",
                            label="Tipo de Referência",
                        )
                        ref_image = gr.Image(type="pil", label="Imagem de Referência", height=260)
                        with gr.Row():
                            auto_crop = gr.Checkbox(value=True, label="Recortar rosto automaticamente")
                            ip_scale = gr.Slider(0.15, 1.0, value=0.65, step=0.05, label="Fidelidade")
                        with gr.Accordion("Aplicar em uma foto de destino", open=False):
                            target_editor = gr.ImageEditor(
                                type="pil", label="(Opcional) Foto Destino — pinte região", height=300
                            )
                        ref_prompt = gr.Textbox(
                            label="Descrição da Cena/Iluminação (PT, EN ou __wildcards__)",
                            lines=3,
                        )
                        with gr.Row():
                            ref_res = gr.Dropdown(
                                choices=[c for c in RESOLUTION_CHOICES if c[1] != "custom"],
                                value="port_896",
                                label="Formato (Nova Cena)",
                            )
                            target_strength = gr.Slider(
                                0.30, 0.95, value=0.75, step=0.05, label="Força no Destino"
                            )
                            ref_translate = gr.Checkbox(value=True, label="Traduzir PT → EN")
                        ref_btn = gr.Button("Gerar com Referência", variant="primary")
                    with gr.Column(scale=1):
                        ref_gallery = gr.Gallery(label="Resultado", columns=1, height=540)
                        with gr.Accordion("Detalhes da geração", open=False):
                            ref_status = gr.Textbox(label="Log IP-Adapter", lines=5, interactive=False)
    
            with gr.Tab("Composição", id="composition"):
                gr.Markdown("Descreva o cenário comum e escolha onde cada sujeito aparece.")
                with gr.Row():
                    with gr.Column(scale=1):
                        multi_scene = gr.Textbox(label="Cenário/Iluminação (comum)", lines=2)
                        multi_layout = gr.Radio(
                            choices=[
                                ("Lado a Lado (A:Esq|B:Dir)", "left_right"),
                                ("Primeiro Plano + Fundo (A:Centro|B:Fundo)", "center_bg"),
                                ("Superior + Inferior (A:Cima|B:Baixo)", "top_bottom"),
                            ],
                            value="left_right",
                            label="Divisão Espacial",
                        )
                        with gr.Row():
                            multi_sub_a = gr.Textbox(label="Sujeito A (ex.: Pessoa)", lines=3)
                            multi_sub_b = gr.Textbox(label="Sujeito B (ex.: Carro/Objeto)", lines=3)
                        with gr.Row():
                            multi_res = gr.Dropdown(
                                choices=[c for c in RESOLUTION_CHOICES if c[1] != "custom"],
                                value="land_1152",
                                label="Formato",
                            )
                            multi_strength = gr.Slider(
                                0.35, 0.78, value=0.58, step=0.02, label="Força Refino Zona"
                            )
                        with gr.Row():
                            multi_translate = gr.Checkbox(value=True, label="Traduzir PT → EN")
                            multi_face_fix = gr.Checkbox(value=True, label="Auto-Fix Rosto")
                        multi_btn = gr.Button("Compor Cena Multi-Sujeito", variant="primary")
                    with gr.Column(scale=1):
                        multi_gallery = gr.Gallery(
                            label="Evolução (1.Base → 2.Zona A → 3.Final)", columns=2, height=540
                        )
                        with gr.Accordion("Detalhes da composição", open=False):
                            multi_status = gr.Textbox(label="Log Multi-Sujeito", lines=4, interactive=False)
    
            with gr.Tab("Editar", id="editor"):
                gr.Markdown(
                    "Usa **Modelo SDXL/Pony** e **LoRA 1** da Aba Criar. Pinte a área para Inpaint ou transforme toda a imagem (Img2Img)."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        edit_editor.render()
                        edit_mode = gr.Radio(
                            choices=[
                                ("Editar área pintada (Inpaint)", "inpaint"),
                                ("Transformar imagem inteira (Img2Img)", "img2img"),
                            ],
                            value="inpaint",
                            label="Modo",
                        )
                        edit_prompt = gr.Textbox(
                            label="O que gerar/alterar (PT, EN ou __wildcards__)",
                            lines=3,
                            placeholder="Ex.: carro esportivo prata no asfalto molhado, luz realista...",
                        )
                        with gr.Row():
                            edit_strength = gr.Slider(
                                0.15, 0.99, value=0.72, step=0.02, label="Força da Alteração"
                            )
                            edit_blur = gr.Slider(0, 32, value=12, step=2, label="Suavização Borda")
                        with gr.Row():
                            edit_translate = gr.Checkbox(value=True, label="Traduzir PT → EN")
                            edit_face_fix = gr.Checkbox(value=False, label="Auto-Fix Rosto pós-edição")
                        edit_btn = gr.Button("Aplicar Edição", variant="primary")
                    with gr.Column(scale=1):
                        edit_gallery.render()
                        edit_to_video.render()
                        edit_status = gr.Textbox(label="Log de Edição", lines=4, interactive=False)

            # ==================== ABA 4: BIBLIOTECA UNIFICADA V5.4 ====================
            with gr.Tab("Biblioteca", id="library") as library_tab:
                lib_status = gr.Textbox(
                    label="Status da Biblioteca",
                    show_label=False,
                    lines=1,
                    max_lines=3,
                    interactive=False,
                    placeholder="Gerencie pré-downloads, cadastre ou edite Modelos e LoRAs de Imagem e Vídeo.",
                )

                with gr.Tabs(elem_id="asset-library"):
                    # ----- SUB-ABA BIBLIOTECA 1: CENTRAL DE PRÉ-DOWNLOAD -----
                    with gr.Tab("Downloads") as downloads_tab:
                        library_downloads = transfer_panel(downloads_tab, "library")
                        library_tab.select(library_downloads[0], library_downloads[1], library_downloads[2],
                                           queue=False, show_progress="hidden")

                    # ----- SUB-ABA BIBLIOTECA 2: LORAS DE VÍDEO (CADASTRO + EDIÇÃO/AGRUPAMENTO) -----
                    with gr.Tab("LoRAs de vídeo"):
                        with gr.Row(equal_height=False):
                            # Coluna Esquerda: Cadastrar LoRA de Vídeo (URL ou Arquivo)
                            with gr.Column(scale=1):
                                gr.Markdown("### Cadastrar LoRA")
                                with gr.Row():
                                    vl_new_name = gr.Textbox(
                                        label="Nome / Apelido",
                                        placeholder="Ex.: Smooth Orbit Cam / MiniMax Cinema",
                                        scale=2,
                                    )
                                    vl_new_group = gr.Dropdown(
                                        choices=get_all_video_lora_groups(),
                                        value="Geral",
                                        allow_custom_value=True,
                                        label="Grupo",
                                        scale=2,
                                    )
                                with gr.Row():
                                    vl_new_family = gr.Dropdown(
                                        choices=VIDEO_LORA_FAMILY_CHOICES,
                                        value=VideoModelFamily.WAN.value,
                                        label="Família do Modelo",
                                    )
                                    vl_new_target = gr.Dropdown(
                                        choices=get_video_target_model_choices(VideoModelFamily.WAN.value),
                                        value="Todos da família",
                                        allow_custom_value=False,
                                        label="Modelo / Variante Alvo",
                                    )
                                with gr.Row():
                                    vl_new_mode = gr.Dropdown(
                                        choices=["Ambos", "Texto", "Imagem"],
                                        value="Ambos",
                                        label="Entrada de vídeo",
                                    )
                                    vl_new_weight = gr.Slider(
                                        0.05, 1.5, value=0.75, step=0.05, label="Peso Padrão"
                                    )
                                    vl_new_scope = gr.Dropdown(
                                        choices=VIDEO_LORA_SCOPE_CHOICES,
                                        value="video",
                                        label="Exibir nos downloads de",
                                    )
                                vl_new_triggers = gr.Textbox(
                                    label="Trigger Words (opcional — extraídas automaticamente do arquivo)",
                                    placeholder="Ex.: cinematic motion, orbit shot",
                                )
                                vl_new_url = gr.Textbox(
                                    label="Link direto HTTPS (Civitai ou Hugging Face)",
                                    placeholder="https://civitai.com/api/download/models/... ou https://huggingface.co/.../resolve/main/adapter.safetensors",
                                )
                                vl_new_file = gr.File(
                                    label="Ou envie arquivo .safetensors local",
                                    file_types=[".safetensors"], height=100,
                                )
                                vl_new_validate = gr.Checkbox(
                                    value=True,
                                    label="Baixar e validar o link agora",
                                )
                                gr.Button("Importar gatilhos do Civitai", size="sm").click(
                                    get_civitai_triggers, [vl_new_url, vl_new_triggers], vl_new_triggers, queue=False)
                                vl_add_btn = gr.Button("💾 Salvar LoRA de Vídeo", variant="primary")
                                vl_add_msg = gr.Markdown("")

                            # Coluna Direita: Editar / Catalogar / Agrupar LoRAs de Vídeo
                            with gr.Column(scale=1):
                                gr.Markdown("### Editar LoRA")
                                with gr.Row():
                                    vl_filter_fam = gr.Dropdown(
                                        choices=["Todas", *[f.value for f in VideoModelFamily]],
                                        value="Todas",
                                        label="Filtrar Família",
                                    )
                                    vl_filter_grp = gr.Dropdown(
                                        choices=["Todos", *get_all_video_lora_groups()],
                                        value="Todos",
                                        label="Filtrar Grupo",
                                    )
                                video_entry = gr.Dropdown(
                                    choices=video_choices(),
                                    value=None,
                                    label="Selecionar LoRA de Vídeo cadastrado",
                                    interactive=True,
                                )
                                with gr.Row():
                                    vl_edit_name = gr.Textbox(label="Nome")
                                    vl_edit_group = gr.Dropdown(
                                        choices=get_all_video_lora_groups(),
                                        value="Geral",
                                        allow_custom_value=True,
                                        label="Grupo",
                                    )
                                vl_edit_source = gr.Textbox(
                                    label="URL de Origem (opcional se já baixado em disco)"
                                )
                                with gr.Row():
                                    vl_edit_family = gr.Dropdown(
                                        choices=[f.value for f in VideoModelFamily],
                                        value=VideoModelFamily.WAN.value,
                                        label="Família",
                                    )
                                    vl_edit_target = gr.Dropdown(
                                        choices=get_video_target_model_choices(),
                                        value="Todos da família",
                                        allow_custom_value=False,
                                        label="Modelo Alvo",
                                    )
                                with gr.Row():
                                    vl_edit_mode = gr.Dropdown(
                                        choices=["Ambos", "Texto", "Imagem"],
                                        value="Ambos",
                                        label="Entrada",
                                    )
                                    vl_edit_weight = gr.Slider(
                                        0.05, 1.5, value=0.75, step=0.05, label="Peso Padrão"
                                    )
                                    vl_edit_scope = gr.Dropdown(
                                        choices=VIDEO_LORA_SCOPE_CHOICES,
                                        value="video",
                                        label="Exibir nos downloads de",
                                    )
                                vl_edit_triggers = gr.Textbox(label="Trigger Words (vírgula)", lines=2)
                                gr.Button("Importar gatilhos do Civitai", size="sm").click(
                                    get_civitai_triggers, [vl_edit_source, vl_edit_triggers], vl_edit_triggers, queue=False)
                                vl_edit_notes = gr.Textbox(label="Notas / Observações", lines=1)
                                with gr.Row():
                                    vl_save_edit_btn = gr.Button("💾 Salvar Alterações", variant="primary")
                                    vl_predownload_btn = gr.Button("⬇️ Pré-baixar")
                                    vl_remove_btn = gr.Button("🗑️ Remover")
                                vl_edit_msg = gr.Markdown("")

                    # ----- SUB-ABA BIBLIOTECA 3: MODELOS & LORAS DE IMAGEM -----
                    with gr.Tab("Imagem"):
                        with gr.Row(equal_height=False):
                            with gr.Column(scale=1):
                                with gr.Accordion("Checkpoint de imagem · Civitai ou arquivo", open=True):
                                    gr.Markdown("Para DiT, escolha a base que fornece o VAE e o codificador de texto.")
                                    with gr.Row():
                                        new_ckpt_name = gr.Textbox(
                                            label="Apelido", placeholder="Ex.: Pony Realism / FLUX Custom"
                                        )
                                        new_ckpt_family = gr.Dropdown(
                                            choices=CHECKPOINT_FAMILIES, value="Pony", label="Família"
                                        )
                                    new_ckpt_src = gr.Textbox(
                                        label="URL Civitai/HF, Repo autor/modelo ou .safetensors",
                                        placeholder="https://civitai.com/api/download/models/... ou autor/repo",
                                    )
                                    new_ckpt_file = gr.File(label="Ou envie o checkpoint", type="filepath", file_types=[".safetensors"], height=95)
                                    component_base = gr.Dropdown(["Automático"], value="Automático", visible=False, label="Base de componentes para arquivo DiT")
                                    def change_base(family):
                                        repos = [r for r, data in IMAGE_BASES.items() if data[0] == family]
                                        return gr.update(choices=repos or ["Automático"], value=base_for(family) or "Automático", visible=bool(repos))
                                    new_ckpt_family.change(change_base, new_ckpt_family, component_base, queue=False)
                                    new_ckpt_validate = gr.Checkbox(value=False, label="Baixar e validar agora")
                                    add_ckpt_btn = gr.Button("Salvar Checkpoint", variant="primary")
    
                                gr.Markdown("---")
                                gr.Markdown("### ➕ Cadastrar LoRA de Imagem")
                                with gr.Row():
                                    new_lora_name = gr.Textbox(
                                        label="Apelido", placeholder="Ex.: Personagem / Estilo Anime"
                                    )
                                    new_lora_group = gr.Dropdown(
                                        choices=LORA_GROUP_CHOICES,
                                        value="Geral",
                                        allow_custom_value=True,
                                        label="Grupo",
                                    )
                                new_lora_src = gr.Textbox(
                                    label="URL Civitai/HF ou .safetensors",
                                    placeholder="https://civitai.com/api/download/models/...",
                                )
                                with gr.Row():
                                    new_lora_family = gr.Dropdown(
                                        choices=LORA_FAMILY_CHOICES,
                                        value=LORA_FAMILY_CHOICES[0],
                                        label="Família",
                                    )
                                    new_lora_w = gr.Slider(0.1, 1.5, value=0.85, step=0.05, label="Peso Padrão")
                                    new_lora_scope = gr.Dropdown(
                                        choices=LORA_SCOPE_CHOICES, value="image", label="Exibir nos downloads de"
                                    )
                                new_lora_file = gr.File(label="Ou envie o arquivo", file_types=[".safetensors"], type="filepath", height=100)
                                new_lora_validate = gr.Checkbox(
                                    value=True,
                                    label="Baixar e validar o link agora",
                                )
                                new_lora_triggers = gr.Textbox(
                                    label="Trigger Words (opcional)", placeholder="Ex.: score_9, purple cape"
                                )
                                gr.Button("Importar gatilhos do Civitai", size="sm").click(
                                    get_civitai_triggers, [new_lora_src, new_lora_triggers], new_lora_triggers, queue=False)
                                add_lora_btn = gr.Button("Salvar LoRA", variant="primary")

                            with gr.Column(scale=1):
                                gr.Markdown("### ✏️ Editar LoRA de Imagem")
                                edit_lid = gr.Dropdown(
                                    choices=LIBRARY.get_removable_lora_choices(),
                                    value=None,
                                    label="LoRA salvo",
                                    elem_id="edit-lora",
                                )
                                with gr.Row():
                                    edit_name = gr.Textbox(label="Nome")
                                    edit_group = gr.Dropdown(
                                        choices=LORA_GROUP_CHOICES,
                                        value="Geral",
                                        allow_custom_value=True,
                                        label="Grupo",
                                    )
                                edit_source = gr.Textbox(label="Link ou caminho")
                                with gr.Row():
                                    edit_base = gr.Textbox(label="Modelo de treino")
                                    edit_family = gr.Dropdown(
                                        LORA_FAMILY_CHOICES, value="Não identificada", label="Família"
                                    )
                                    edit_scope = gr.Dropdown(
                                        choices=LORA_SCOPE_CHOICES, value="image", label="Exibir nos downloads de"
                                    )
                                edit_triggers = gr.Textbox(
                                    label="Triggers (vírgula)", lines=2, elem_id="edit-tags"
                                )
                                gr.Button("Importar gatilhos do Civitai", size="sm").click(
                                    get_civitai_triggers, [edit_source, edit_triggers], edit_triggers, queue=False)
                                edit_weight = gr.Slider(0.1, 1.5, value=0.85, step=0.05, label="Peso padrão")
                                with gr.Row():
                                    save_lora_changes = gr.Button("Salvar alterações", variant="primary")
                                    reclassify_btn = gr.Button("Reclassificar famílias automáticas")

                                with gr.Accordion("🗑️ Remover Cadastros & Presets Técnicos", open=False):
                                    with gr.Row():
                                        rem_ckpt_dd = gr.Dropdown(
                                            choices=LIBRARY.get_removable_checkpoint_choices(),
                                            label="Modelo customizado",
                                        )
                                        rem_ckpt_btn = gr.Button("Remover Checkpoint")
                                    with gr.Row():
                                        rem_lora_dd = gr.Dropdown(
                                            choices=LIBRARY.get_removable_lora_choices(), label="LoRA salvo"
                                        )
                                        rem_lora_btn = gr.Button("Remover LoRA")
                                    with gr.Row():
                                        new_pos_name = gr.Textbox(
                                            label="Novo Preset Técnico (da Aba Criar)",
                                            placeholder="Ex.: Minha Config Foto Rua",
                                        )
                                        save_pos_btn = gr.Button("Salvar Preset")

                    # ----- SUB-ABA BIBLIOTECA 4: CATÁLOGO & BACKUP (.ZIP) -----
                    with gr.Tab("Catálogo e backup"):
                        lib_summary = gr.HTML(LIBRARY.summary_html(), elem_id="compatibility")
                        with gr.Row():
                            export_lib_btn = gr.DownloadButton(
                                label="📦 Baixar Backup Portátil (.ZIP)",
                                value=initial_backup_zip,
                                variant="primary",
                            )
                            refresh_library_btn = gr.Button("🔄 Atualizar Catálogo e ZIP")
                        with gr.Row():
                            import_lib_file = gr.File(
                                label="Importar / Mesclar Backup (.ZIP ou .JSON)",
                                file_types=[".zip", ".json"],
                            )
                            merge_btn = gr.Button("Mesclar backup com biblioteca")

            # ==================== ABAS ARQUIVADAS (MANTIDAS VISÍVEIS, ZERO CUSTO EM BACKGROUND) ====================
            with gr.Tab("Sistema", id="system") as system_tab:
                gr.Markdown("Os ajustes de renderização se aplicam a **Editar**, **Referência** e **Composição**.")
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### Renderização")
                        with gr.Row():
                            manual_accel = gr.Dropdown(
                                choices=ACCEL_CHOICES, value="none", label="Acelerador"
                            )
                            manual_sampler = gr.Dropdown(
                                choices=SAMPLER_CHOICES, value="dpmpp_2m_karras", label="Sampler"
                            )
                        with gr.Row():
                            manual_steps = gr.Slider(4, 50, value=28, step=1, label="Passos")
                            manual_cfg = gr.Slider(1.0, 12.0, value=5.5, step=0.1, label="CFG Scale")
                            other_seed = gr.Number(value=-1, precision=0, label="Seed (-1 = aleatória)")
                        with gr.Accordion("Prompt negativo, saída e memória", open=False):
                            negative_base = gr.Textbox(
                                label="Prompt Negativo Base",
                                lines=2,
                                value="low quality, worst quality, blurry, watermark, text, deformed, bad anatomy, extra limbs",
                            )
                            with gr.Row():
                                anatomy_boost = gr.Checkbox(value=True, label="Reforço anatomia automático")
                                use_family_tags = gr.Checkbox(
                                    value=True, label="Auto-tags Família (Pony/Illustrious/NoobAI)"
                                )
                            with gr.Row():
                                img_format = gr.Radio(["PNG", "JPEG", "WEBP"], value="PNG", label="Formato Saída")
                                img_quality = gr.Slider(70, 100, value=95, step=1, label="Qualidade JPG/WEBP")
                            with gr.Row():
                                use_offload = gr.Checkbox(value=ENGINE.recommended_offload, label=offload_label)
                                use_vae_fp16_fix = gr.Checkbox(
                                    value=False, label="VAE FP16-Fix na T4 (decode rápido)"
                                )
                    with gr.Column(scale=1):
                        gr.Markdown("### Memória e armazenamento")
                        sys_status = gr.Textbox(
                            label="Telemetria (clique em Atualizar Telemetria ou abra esta aba)",
                            value=f"GPU: {ENGINE.gpu_name} ({ENGINE.vram_gb:.1f} GB) — Clique em 'Atualizar Telemetria' para inspecionar disco e VRAM.",
                            lines=9,
                            interactive=False,
                        )
                        with gr.Row():
                            refresh_sys_btn = gr.Button("Atualizar Telemetria")
                            clear_vram_btn = gr.Button("Limpar VRAM (Imagem + Vídeo)", variant="stop")
                            clear_disk_btn = gr.Button("Limpar Cache Disco")
                        with gr.Accordion("Hugging Face · acesso a modelos", open=False):
                            gr.Markdown("Prefira **HF_TOKEN** nos Secrets do Colab. Para modelos restritos, aceite os termos com a mesma conta. A chave vale para toda a sessão do servidor.")
                            hf_key = gr.Textbox(type="password", label="Token de leitura")
                            hf_apply = gr.Button("Validar e usar nesta sessão")
                            hf_msg = gr.Markdown("HF_TOKEN configurado." if os.environ.get("HF_TOKEN") else "Nenhum HF_TOKEN configurado.")
                            hf_apply.click(apply_hf_token, hf_key, [hf_key, hf_msg], queue=False, api_visibility="private")
                        with gr.Accordion("Chaves Civitai e modelos de referência", open=False):
                            gr.Markdown("### Autenticação Civitai (.com e .red — roteamento automático)")
                            with gr.Row():
                                civitai_token_in = gr.Textbox(
                                    label="API Key civitai.com", placeholder="Chave .com (só RAM)", type="password"
                                )
                                civitai_red_token_in = gr.Textbox(
                                    label="API Key civitai.red", placeholder="Chave .red (só RAM)", type="password"
                                )
                            apply_token_btn = gr.Button("Aplicar Chaves")
                            with gr.Row():
                                preload_face_btn = gr.Button("Pré-baixar IP-Adapter Face")
                                preload_plus_btn = gr.Button("Pré-baixar IP-Adapter Plus")
                        drive_toggle = gr.Checkbox(
                            value=False, label="Salvar imagens automaticamente no Google Drive"
                        )
                        sys_msg = gr.Textbox(label="Retorno do Sistema", interactive=False)

                system_tab.select(fn=lambda: ENGINE.get_status_text(), outputs=sys_status, queue=False)

        # ==================== EVENTOS DE FILTRO NA ABA CRIAR IMAGEM ====================
        selectors = [lora_dd, *mix_ids]
        img_family_filter.change(
            fn=filter_image_checkpoints,
            inputs=[img_family_filter, ckpt_dd],
            outputs=ckpt_dd,
            queue=False,
        )
        gr.on(
            [lora_grp_filter.change, lora_fam_filter.change],
            fn=filter_image_loras,
            inputs=[lora_grp_filter, lora_fam_filter, *selectors],
            outputs=selectors,
            queue=False,
            show_progress="hidden",
        )

        # ==================== EVENTOS DE LORAS DE VÍDEO NA BIBLIOTECA ====================
        vl_new_family.change(
            lambda f: gr.update(choices=get_video_target_model_choices(f), value="Todos da família"),
            vl_new_family,
            vl_new_target,
            queue=False,
        )
        vl_edit_family.input(
            lambda f: gr.update(choices=get_video_target_model_choices(f), value="Todos da família"),
            vl_edit_family,
            vl_edit_target,
            queue=False,
        )
        gr.on(
            [vl_filter_fam.change, vl_filter_grp.change],
            _filter_video_lora_dropdown,
            [vl_filter_fam, vl_filter_grp, video_entry],
            video_entry,
            queue=False,
        )
        video_entry.change(
            library_video_fields,
            video_entry,
            [
                vl_edit_name,
                vl_edit_source,
                vl_edit_family,
                vl_edit_target,
                vl_edit_group,
                vl_edit_mode,
                vl_edit_triggers,
                vl_edit_weight,
                vl_edit_scope,
                vl_edit_notes,
            ],
            queue=False,
        )

        video_saved = vl_add_btn.click(
            import_video_lora,
            [
                vl_new_file,
                vl_new_url,
                vl_new_name,
                vl_new_family,
                vl_new_mode,
                vl_new_target,
                vl_new_group,
                vl_new_triggers,
                vl_new_weight,
                vl_new_validate,
                vl_new_scope,
                gr.State(""),
            ],
            [video_entry, vl_add_msg],
            **GPU_QUEUE,
        )
        video_edited = vl_save_edit_btn.click(
            handle_save_video_lora_edit,
            [
                video_entry,
                vl_edit_name,
                vl_edit_source,
                vl_edit_family,
                vl_edit_target,
                vl_edit_group,
                vl_edit_mode,
                vl_edit_triggers,
                vl_edit_weight,
                vl_edit_scope,
                vl_edit_notes,
                vl_filter_fam,
                vl_filter_grp,
            ],
            [video_entry, vl_filter_grp, vl_new_group, export_lib_btn, lib_summary, vl_edit_msg],
            queue=False,
        ).then(fn=library_downloads[0], inputs=library_downloads[1], outputs=library_downloads[2], queue=False)

        vl_predownload_btn.click(
            handle_enqueue_single_video_lora,
            video_entry,
            vl_edit_msg,
            queue=False,
        ).then(fn=library_downloads[0], inputs=library_downloads[1], outputs=library_downloads[2], queue=False)

        video_removed = vl_remove_btn.click(
            forget_video_lora,
            video_entry,
            [video_entry, vl_edit_msg],
            **GPU_QUEUE,
        )

        for event in (video_saved, video_removed):
            event.success(
                lambda: (
                    gr.update(value=LIBRARY.export_backup_zip()),
                    LIBRARY.summary_html(),
                    gr.update(choices=["Todos", *get_all_video_lora_groups()]),
                    gr.update(choices=get_all_video_lora_groups()),
                ),
                outputs=[export_lib_btn, lib_summary, vl_filter_grp, vl_edit_group],
                queue=False,
            ).then(fn=library_downloads[0], inputs=library_downloads[1], outputs=library_downloads[2], queue=False)

        library_tab.select(
            lambda fam, grp, cur: _filter_video_lora_dropdown(fam, grp, cur),
            inputs=[vl_filter_fam, vl_filter_grp, video_entry],
            outputs=video_entry,
            queue=False,
        )

        # ==================== EVENTOS PRINCIPAIS (CRIAR IMAGEM) ====================
        quality_profile.change(
            lambda v: gr.update(visible=v == "manual"), quality_profile, manual_panel, queue=False
        )
        res_choice.change(
            lambda v: gr.update(visible=v == "custom"), res_choice, size_panel, queue=False
        )
        quality_profile.input(
            lambda v: gr.update(open=True) if v == "manual" else gr.update(),
            quality_profile,
            advanced,
            queue=False,
        )
        res_choice.input(
            lambda v: gr.update(open=True) if v == "custom" else gr.update(),
            res_choice,
            advanced,
            queue=False,
        )

        gr.on(
            triggers=[c.change for c in selectors],
            fn=mix_label,
            inputs=selectors,
            outputs=lora_panel,
            queue=False,
            show_progress="hidden",
        )
        for slot_dd, slot_hint in zip(mix_ids, mix_hints):
            gr.on(
                triggers=[slot_dd.change, ckpt_dd.change],
                fn=extra_hint,
                inputs=[slot_dd, ckpt_dd],
                outputs=slot_hint,
                queue=False,
                show_progress="hidden",
            )
        lora_dd.change(lambda: False, outputs=compare_lora, queue=False)

        summary_inputs = [
            quality_profile,
            create_accel,
            create_sampler,
            create_steps,
            create_cfg,
            manual_face_fix,
        ]
        for comp in summary_inputs:
            comp.change(fn=profile_summary, inputs=summary_inputs, outputs=effective, queue=False)

        use_edited_final.change(
            lambda a: gr.update(
                label="Prompt principal · ignorado" if a else "Prompt (suporta __wildcards__ e PT→EN)"
            ),
            use_edited_final,
            character_prompt,
            queue=False,
        )
        compare_lora.change(
            lambda a: (
                gr.update(interactive=not a),
                gr.update(value="Comparar 3 pesos" if a else "Gerar imagem"),
            ),
            compare_lora,
            [num_images, gen_btn],
            queue=False,
        )
        random_seed.click(fn=lambda: -1, outputs=seed_in, queue=False)

        for field in (edited_pos_prompt, edited_neg_prompt):
            field.input(
                fn=count_edited,
                inputs=[ckpt_dd, edited_pos_prompt, edited_neg_prompt],
                outputs=token_info_md,
                trigger_mode="always_last",
            )

        ckpt_dd.change(fn=on_ckpt_change_only, inputs=[ckpt_dd, lora_dd], outputs=[compat_banner_md])
        lora_dd.input(
            fn=on_model_or_lora_change,
            inputs=[ckpt_dd, lora_dd],
            outputs=[lora_weight_slider, lora_hint_md, compat_banner_md],
        )
        pos_preset_dd.input(
            fn=on_positive_preset_select, inputs=[pos_preset_dd], outputs=[positive_tech_prompt]
        )
        apply_assist_btn.click(
            fn=apply_scene_assistants,
            inputs=[style_assist, camera_assist, lighting_assist, env_assist, environment_prompt],
            outputs=[environment_prompt, positive_tech_prompt],
        )
        clear_tech_btn.click(fn=lambda: "", outputs=[positive_tech_prompt], queue=False)
        preview_prompt_btn.click(
            fn=build_preview_prompt,
            inputs=[
                ckpt_dd,
                lora_dd,
                character_prompt,
                scene_action_prompt,
                environment_prompt,
                positive_tech_prompt,
                translate_pt,
                auto_triggers,
                style_assist,
                negative_base,
                anatomy_boost,
                use_family_tags,
                *mix_fields,
            ],
            outputs=[edited_pos_prompt, edited_neg_prompt, token_info_md, live_log_box],
        )

        creation_fields = [
            ckpt_dd,
            lora_dd,
            lora_weight_slider,
            quality_profile,
            res_choice,
            num_images,
            character_prompt,
            scene_action_prompt,
            environment_prompt,
            positive_tech_prompt,
            translate_pt,
            auto_triggers,
            style_assist,
            use_edited_final,
            edited_pos_prompt,
            edited_neg_prompt,
            create_accel,
            create_sampler,
            create_steps,
            create_cfg,
            seed_in,
            negative_base,
            anatomy_boost,
            use_family_tags,
            custom_w,
            custom_h,
            manual_face_fix,
            face_strength,
            img_format,
            img_quality,
        ]

        save_recipe_btn.click(
            fn=store_creation,
            inputs=[recipe_name, *creation_fields, *mix_fields],
            outputs=[recipe_dd, recipe_status, export_lib_btn, lib_summary],
            **GPU_QUEUE,
        )
        load_recipe_btn.click(
            fn=restore_creation,
            inputs=recipe_dd,
            outputs=[
                *creation_fields,
                *mix_fields,
                recipe_name,
                lora_hint_md,
                compat_banner_md,
                recipe_status,
                pos_preset_dd,
            ],
            **GPU_QUEUE,
        )
        preload_btn.click(
            fn=preload_creation,
            inputs=[
                ckpt_dd,
                lora_dd,
                lora_weight_slider,
                *summary_inputs,
                use_offload,
                use_vae_fp16_fix,
                *mix_fields,
            ],
            outputs=[status_box, live_log_box],
            show_progress="hidden",
            **GPU_QUEUE,
        )
        gen_btn.click(
            fn=lambda: ("", -1, None),
            outputs=[selected_path_state, selected_seed_box, zip_file],
            queue=False,
        )
        gen_btn.click(
            fn=run_txt2img,
            **GPU_QUEUE,
            inputs=[*creation_fields, use_offload, use_vae_fp16_fix, compare_lora, *mix_fields],
            show_progress_on=[gallery],
            outputs=[
                gallery,
                status_box,
                batch_state,
                edited_pos_prompt,
                edited_neg_prompt,
                token_info_md,
                live_log_box,
            ],
        )
        stop_btn.click(fn=stop_batch, queue=False, outputs=[status_box, live_log_box])
        refresh_log_btn.click(fn=get_recent_logs, outputs=[live_log_box], queue=False)
        clear_log_btn.click(fn=clear_ui_logs, outputs=[live_log_box], queue=False)
        gallery.select(
            fn=on_gallery_select,
            inputs=[batch_state],
            outputs=[selected_path_state, selected_seed_box],
            queue=False,
        )
        use_seed_btn.click(fn=lambda s: s, inputs=[selected_seed_box], outputs=[seed_in], queue=False)
        send_edit_btn.click(
            fn=send_selected_to_editor,
            inputs=[selected_path_state],
            outputs=[edit_editor, status_box],
            queue=False,
        ).then(fn=lambda: gr.update(selected="editor"), outputs=tabs, queue=False)
        zip_btn.click(fn=export_zip, inputs=[batch_state], outputs=[zip_file, status_box], queue=False)

        # Editar, Referência e Composição
        edit_btn.click(
            **GPU_QUEUE,
            fn=run_edit_inpaint,
            inputs=[
                edit_editor,
                edit_mode,
                ckpt_dd,
                lora_dd,
                lora_weight_slider,
                edit_prompt,
                edit_translate,
                edit_strength,
                edit_blur,
                edit_face_fix,
                manual_accel,
                manual_sampler,
                manual_steps,
                manual_cfg,
                other_seed,
                negative_base,
                anatomy_boost,
                img_format,
                img_quality,
                use_offload,
                use_vae_fp16_fix,
            ],
            outputs=[edit_gallery, edit_status],
        )
        ref_btn.click(
            **GPU_QUEUE,
            fn=run_ip_adapter_generation,
            inputs=[
                ref_mode,
                ref_image,
                auto_crop,
                ip_scale,
                target_editor,
                target_strength,
                ckpt_dd,
                lora_dd,
                lora_weight_slider,
                ref_prompt,
                ref_translate,
                ref_res,
                manual_accel,
                manual_sampler,
                manual_steps,
                manual_cfg,
                other_seed,
                negative_base,
                anatomy_boost,
                img_format,
                img_quality,
                use_offload,
                use_vae_fp16_fix,
            ],
            outputs=[ref_gallery, ref_status],
        )
        multi_btn.click(
            **GPU_QUEUE,
            fn=run_multi_subject_composer,
            inputs=[
                multi_scene,
                multi_layout,
                multi_sub_a,
                multi_sub_b,
                multi_strength,
                multi_res,
                multi_face_fix,
                multi_translate,
                ckpt_dd,
                lora_dd,
                lora_weight_slider,
                manual_accel,
                manual_sampler,
                manual_steps,
                manual_cfg,
                other_seed,
                negative_base,
                anatomy_boost,
                img_format,
                img_quality,
                use_offload,
                use_vae_fp16_fix,
            ],
            outputs=[multi_gallery, multi_status],
        )

        # ==================== EVENTOS BIBLIOTECA (IMAGEM & BACKUP) ====================
        lib_common_out = [
            ckpt_dd,
            rem_ckpt_dd,
            lora_dd,
            rem_lora_dd,
            pos_preset_dd,
            export_lib_btn,
            lib_summary,
        ]
        refresh_slots = dict(
            fn=refresh_mix,
            inputs=[edit_lid, *selectors],
            outputs=[edit_lid, *selectors],
            queue=False,
            show_progress="hidden",
        )

        edit_lid.change(
            fn=edit_fields_ui,
            inputs=edit_lid,
            outputs=[
                edit_name,
                edit_source,
                edit_base,
                edit_family,
                edit_triggers,
                edit_weight,
                edit_group,
                edit_scope,
            ],
            queue=False,
        )
        add_ckpt_btn.click(
            **GPU_QUEUE,
            fn=handle_add_checkpoint,
            inputs=[new_ckpt_name, new_ckpt_src, new_ckpt_family, new_ckpt_validate, lora_dd, component_base, new_ckpt_file],
            outputs=lib_common_out + [compat_banner_md, new_ckpt_name, new_ckpt_src, lib_status],
        ).then(lambda: None, outputs=new_ckpt_file, queue=False).then(fn=library_downloads[0], inputs=library_downloads[1], outputs=library_downloads[2], queue=False)

        def add_image_asset(*args):
            result = handle_add_lora(*args)
            return (*result, gr.update() if result[-1].startswith("ERRO:") else None)

        add_lora_btn.click(
            **GPU_QUEUE,
            fn=add_image_asset,
            inputs=[
                new_lora_name,
                new_lora_src,
                new_lora_w,
                new_lora_triggers,
                new_lora_family,
                new_lora_validate,
                ckpt_dd,
                new_lora_group,
                new_lora_scope,
                new_lora_file,
            ],
            outputs=lib_common_out
            + [
                lora_weight_slider,
                lora_hint_md,
                compat_banner_md,
                new_lora_name,
                new_lora_src,
                new_lora_triggers,
                lib_status,
                new_lora_file,
            ],
        ).then(**refresh_slots).then(fn=library_downloads[0], inputs=library_downloads[1], outputs=library_downloads[2], queue=False)

        save_lora_changes.click(
            **GPU_QUEUE,
            fn=update_lora,
            inputs=[
                edit_lid,
                edit_name,
                edit_source,
                edit_base,
                edit_family,
                edit_triggers,
                edit_weight,
                ckpt_dd,
                lora_dd,
                edit_group,
                edit_scope,
            ],
            outputs=lib_common_out + [lora_weight_slider, lora_hint_md, compat_banner_md, lib_status],
        ).then(**refresh_slots).then(fn=library_downloads[0], inputs=library_downloads[1], outputs=library_downloads[2], queue=False)

        reclassify_btn.click(
            **GPU_QUEUE,
            fn=handle_reclassify_loras,
            inputs=[ckpt_dd, lora_dd],
            outputs=lib_common_out + [compat_banner_md, lib_status],
        ).then(**refresh_slots)

        rem_ckpt_btn.click(
            **GPU_QUEUE,
            fn=handle_remove_checkpoint,
            inputs=[rem_ckpt_dd, lora_dd],
            outputs=lib_common_out + [compat_banner_md, lib_status],
        ).then(fn=library_downloads[0], inputs=library_downloads[1], outputs=library_downloads[2], queue=False)

        rem_lora_btn.click(
            **GPU_QUEUE,
            fn=handle_remove_lora,
            inputs=[rem_lora_dd, ckpt_dd],
            outputs=lib_common_out + [lora_weight_slider, lora_hint_md, compat_banner_md, lib_status],
        ).then(**refresh_slots).then(fn=library_downloads[0], inputs=library_downloads[1], outputs=library_downloads[2], queue=False)

        save_pos_btn.click(
            **GPU_QUEUE,
            fn=handle_save_positive_preset,
            inputs=[new_pos_name, positive_tech_prompt],
            outputs=lib_common_out + [new_pos_name, lib_status],
        )

        merge_btn.click(
            **GPU_QUEUE,
            fn=handle_import_library,
            inputs=[import_lib_file],
            outputs=lib_common_out + [import_lib_file, lib_status],
        ).then(fn=recipe_choices, outputs=recipe_dd, queue=False).then(**refresh_slots).then(
            fn=library_downloads[0], inputs=library_downloads[1], outputs=library_downloads[2], queue=False
        )

        demo.load(
            fn=lambda: (*_library_refresh_outputs(), recipe_choices()),
            outputs=lib_common_out + [recipe_dd],
            queue=False,
        ).then(**refresh_slots)

        refresh_library_btn.click(
            **GPU_QUEUE,
            fn=lambda: (
                *_library_refresh_outputs(),
                recipe_choices(),
                f"Cadastros atualizados. {LIBRARY.sync_status}",
            ),
            outputs=lib_common_out + [recipe_dd, lib_status],
        ).then(**refresh_slots).then(fn=library_downloads[0], inputs=library_downloads[1], outputs=library_downloads[2], queue=False)

        # ==================== EVENTOS SISTEMA ====================
        apply_token_btn.click(
            fn=apply_civitai_tokens,
            inputs=[civitai_token_in, civitai_red_token_in],
            outputs=[sys_status, sys_msg, live_log_box],
        )
        preload_face_btn.click(
            **GPU_QUEUE,
            fn=partial(preload_ip_adapter, "face"),
            inputs=[ckpt_dd, use_offload, use_vae_fp16_fix],
            outputs=[sys_status, sys_msg, live_log_box],
        )
        preload_plus_btn.click(
            **GPU_QUEUE,
            fn=partial(preload_ip_adapter, "plus"),
            inputs=[ckpt_dd, use_offload, use_vae_fp16_fix],
            outputs=[sys_status, sys_msg, live_log_box],
        )
        drive_toggle.change(
            **GPU_QUEUE,
            fn=lambda en: (ENGINE.set_drive_mode(en), ENGINE.get_status_text(), get_recent_logs()),
            inputs=[drive_toggle],
            outputs=[sys_msg, sys_status, live_log_box],
        )
        refresh_sys_btn.click(fn=lambda: ENGINE.get_status_text(), outputs=[sys_status], queue=False)
        clear_vram_btn.click(
            **GPU_QUEUE,
            fn=lambda: (
                f"{ENGINE.unload_all()} {VIDEO_ENGINE.unload_all()}",
                ENGINE.get_status_text(),
                get_recent_logs(),
            ),
            outputs=[sys_msg, sys_status, live_log_box],
        )
        clear_disk_btn.click(
            **GPU_QUEUE,
            fn=lambda: (clear_disk_cache(), ENGINE.get_status_text(), get_recent_logs()),
            outputs=[sys_msg, sys_status, live_log_box],
        )

    return demo


STUDIO_CSS = """
.gradio-container { width: min(97vw, 1580px) !important; max-width: none !important; margin: 0 auto !important; }
.dolly-head { display:flex; align-items:center; justify-content:space-between; padding:8px 4px 12px; border-bottom:1px solid var(--border-color-primary); margin-bottom:6px; }
.dolly-head b { font-size:24px; letter-spacing:-1.0px; }
.dolly-head span { color:#0d9488; font-weight:600; }
.dolly-head small { font-size:12px; letter-spacing:.03em; opacity:.78; }
#lora-panel .prose, #video-lora-panel .prose { padding:2px 8px; font-size:13px; }
#preload, #video-preload { align-self:center; min-height:42px; margin:10px 4px 0 0; font-weight:600; }
.cat-pill { display:inline-block; padding:2px 7px; border-radius:6px; font-size:11.5px; background:rgba(13,148,136,.15); color:#0d9488; font-weight:600; margin-right:5px; }
.transfer-list { max-height:300px; overflow:auto; border:1px solid var(--border-color-primary); border-radius:12px; margin-bottom:6px; }
.transfer-list>div { display:grid; grid-template-columns:minmax(220px,1.4fr) 135px 1.8fr; gap:12px; padding:9px 14px; align-items:center; font-size:13.5px; overflow-wrap:anywhere; }
.transfer-list>div:nth-child(odd) { background:rgba(100,140,150,.08); }
.transfer-list small { font-size:12.5px; font-variant-numeric:tabular-nums; }
.transfer-list span { color:var(--body-text-color-subdued); font-weight:500; }
@media(max-width:700px){ .transfer-list>div { grid-template-columns:1fr 115px; } .transfer-list small { grid-column:1/-1; } }
#compatibility { width:100%; min-width:0; overflow:hidden; }
.matrix-card { padding:16px 20px; border:1px solid var(--border-color-primary); border-radius:16px; background:var(--block-background-fill); color:var(--body-text-color); }
.matrix-card h3 { display:flex; justify-content:space-between; align-items:center; gap:12px; font-size:18px; margin:0 0 12px; }
.matrix-card small { font-size:13px; font-weight:400; opacity:.8; }
.matrix-card details { margin:12px 0 6px; font-size:13.5px; overflow-wrap:anywhere; }
.matrix-card summary { cursor:pointer; font-weight:600; }
.matrix-scroll { max-height:min(38vh,370px); overflow:auto; border-radius:10px; border:1px solid var(--border-color-primary); }
#compatibility .matrix-scroll table { margin:0; padding:0; border:0; display:table; width:100%; min-width:850px; table-layout:fixed; border-collapse:separate; border-spacing:0; }
#compatibility .matrix-scroll th, #compatibility .matrix-scroll td { border:0; padding:8px 11px; text-align:left; font-size:13.5px; line-height:1.38; vertical-align:middle; overflow-wrap:anywhere; white-space:normal; border-bottom:1px solid var(--border-color-primary); }
#compatibility .matrix-scroll th { position:sticky; top:0; z-index:1; background:#155e59; color:white; font-weight:600; }
.matrix-scroll td:first-child { font-weight:600; }
.matrix-scroll tr:nth-child(even) td { background:rgba(100,140,150,.07); }
#workspace, #video-workspace { gap:24px; padding-top:10px; }
#controls, #viewer, #video-controls, #video-viewer { gap:10px; }
#controls, #video-controls { --block-title-background-fill:transparent; --block-title-padding:0; --block-title-text-color:var(--body-text-color-subdued); }
#workspace .wrap, #video-workspace .wrap { min-width:0; }
#workspace input, #workspace textarea, #video-workspace input, #video-workspace textarea { font-family:system-ui,sans-serif; }
#controls .wrap input, #video-controls .wrap input { text-overflow:ellipsis; padding-right:24px; }
#viewer, #video-viewer { position:sticky; top:12px; align-self:flex-start; }
#job-status { border-left:3px solid #0d9488; }
#mainprompt textarea, #video-main-prompt textarea { font-size:15.5px; line-height:1.5; }
#video-final-prompt textarea { font-size:14px; line-height:1.45; border-left:3px solid #0d9488; }
#create-actions button, #video-actions button { min-height:46px; font-weight:600; border-radius:12px; }
#create-actions button.primary, #video-actions button.primary { background:#08796b; color:white; border-color:#08796b; }
#create-actions button.primary:hover, #video-actions button.primary:hover { background:#066459; }
#job-status textarea { font-size:14px; font-weight:500; }
#results, #video-result { border-radius:14px; }
#video-model-dd { font-weight:600; }
#model-support { font-size:0.86rem; line-height:1.45; padding:4px 8px; }
#asset-library > .tabitem { padding: 16px 10px; }
#asset-library h3 { font-size: 17px; color: var(--body-text-color); }
@media(max-width:900px){ #viewer, #video-viewer { position: static; } #video-controls, #video-viewer { min-width: min(100%, 330px) !important; } }
@media(max-width:760px){ #workspace, #video-workspace { gap:14px; } #results, #video-result { height:320px !important; } }
"""


def launch_app(share: Optional[bool] = None, inline: Optional[bool] = None):
    """Inicializa e publica a interface Gradio 6.x do Dolly Studio 5.4 com fila serializada de GPU."""
    demo = build_ui()
    is_public = (os.getenv("DOLLY_PUBLIC", "1") == "1") if share is None else bool(share)
    is_inline = (not is_public) if inline is None else bool(inline)
    return demo.queue(max_size=16, default_concurrency_limit=1).launch(
        share=is_public,
        inline=is_inline,
        debug=True,
        show_error=True,
        css=STUDIO_CSS,
        ssr_mode=False,
        theme=gr.themes.Soft(
            primary_hue="teal",
            neutral_hue="slate",
            font=["system-ui", "sans-serif"],
        ),
    )
