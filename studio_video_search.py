"""Busca de LoRAs de vídeo no Civitai e Hugging Face — integração 1-clique com a Biblioteca."""
from dataclasses import asdict, dataclass
from functools import partial
import re
from tempfile import TemporaryDirectory
from threading import Lock
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import requests

from studio_core import CIVITAI_RED_TOKEN, CIVITAI_TOKEN, ENGINE, resolve_civitai_url_and_token, ui_log
from studio_download import fetch
from studio_video_models import (
    VideoModality,
    VideoModelFamily,
    get_model_choices,
    get_model_spec,
    validate_lora_compatibility,
)


@dataclass
class LoRASearchResult:
    id: str
    name: str
    description: str
    model: str
    base_model: str
    tags: List[str]
    trigger_words: List[str]
    download_url: str
    preview_images: List[str]
    rating: float
    download_count: int
    source: str  # "civitai" | "huggingface"
    nsfw: bool = False
    file_size_mb: float = 0.0
    uploaded_at: str = ""
    username: str = ""


@dataclass
class SearchFilters:
    query: str = ""
    model_family: Optional[VideoModelFamily] = None
    modality: Optional[str] = None
    nsfw: bool = False
    sort_by: str = "downloads"
    limit: int = 20
    page: int = 1


# ============================================================
# CIVITAI API
# ============================================================

CIVITAI_BASE = "https://civitai.com/api/v1"
CIVITAI_HEADERS = {"User-Agent": "DollyStudio/5.1"}

CIVITAI_SORT_MAP = {
    "rating": "Highest Rated",
    "downloads": "Most Downloaded",
    "newest": "Newest",
    "updated": "Newest",
}

CIVITAI_FAMILY_KEYWORDS = {
    VideoModelFamily.WAN: "wan",
    VideoModelFamily.COGVIDEO: "cogvideo",
    VideoModelFamily.LTX: "ltx",
    VideoModelFamily.HUNYUAN: "hunyuan",
    VideoModelFamily.KREA: "krea",
    VideoModelFamily.MINIMAX: "minimax",
    VideoModelFamily.FLUX: "flux",
    VideoModelFamily.QWEN: "qwen",
    VideoModelFamily.ZIMAGE: "z-image",
}


def _get_civitai_token() -> str:
    return getattr(ENGINE, "civitai_token", "") or CIVITAI_TOKEN


def search_civitai_loras(filters: SearchFilters) -> List[LoRASearchResult]:
    """Busca LoRAs no Civitai usando parâmetros compatíveis com a API v1."""
    token = _get_civitai_token()
    headers = CIVITAI_HEADERS.copy()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    query_terms: List[str] = []
    if filters.query:
        query_terms.append(filters.query.strip())
    if filters.model_family and filters.model_family in CIVITAI_FAMILY_KEYWORDS:
        kw = CIVITAI_FAMILY_KEYWORDS[filters.model_family]
        if kw not in " ".join(query_terms).lower():
            query_terms.append(kw)
    elif not query_terms:
        query_terms.append("wan video")

    if filters.modality:
        query_terms.append(filters.modality)

    params: Dict[str, Any] = {
        "types": "LORA",
        "sort": CIVITAI_SORT_MAP.get(filters.sort_by, "Most Downloaded"),
        "limit": min(max(int(filters.limit), 1), 50),
        "page": max(int(filters.page), 1),
        "nsfw": "true" if filters.nsfw else "false",
    }
    if query_terms:
        params["query"] = " ".join(query_terms)

    try:
        response = requests.get(f"{CIVITAI_BASE}/models", params=params, headers=headers, timeout=15)
        response.raise_for_status()
        data = response.json()

        results: List[LoRASearchResult] = []
        for item in data.get("items", []):
            versions = item.get("modelVersions") or []
            if not versions:
                continue

            first_ver = versions[0]
            base_model = first_ver.get("baseModel", "") or ""

            triggers: List[str] = []
            for ver in versions:
                for tw in ver.get("trainedWords") or []:
                    if tw and tw not in triggers:
                        triggers.append(str(tw))

            download_url = ""
            file_size = 0.0
            for ver in versions:
                for f in ver.get("files") or []:
                    fname = str(f.get("name", ""))
                    if fname.lower().endswith(".safetensors"):
                        download_url = f.get("downloadUrl", "")
                        file_size = float(f.get("sizeKB", 0)) / 1024.0
                        break
                if download_url:
                    break
            if not download_url:
                continue

            previews: List[str] = []
            for ver in versions:
                for img in ver.get("images") or []:
                    url_img = img.get("url", "")
                    if url_img and not url_img.lower().endswith(".mp4"):
                        previews.append(url_img)
                        if len(previews) >= 3:
                            break
                if len(previews) >= 3:
                    break

            raw_tags = item.get("tags") or []
            tags = [t.get("name", "") if isinstance(t, dict) else str(t) for t in raw_tags]
            stats = item.get("stats") or {}
            rating = float(stats.get("rating") or stats.get("thumbsUpCount", 0) or 0.0)

            results.append(
                LoRASearchResult(
                    id=f"civitai_{item.get('id')}",
                    name=item.get("name", "Unknown"),
                    description=(item.get("description") or "")[:500],
                    model=item.get("type", "LORA"),
                    base_model=base_model,
                    tags=[t for t in tags if t],
                    trigger_words=triggers[:10],
                    download_url=download_url,
                    preview_images=previews,
                    rating=rating,
                    download_count=int(stats.get("downloadCount", 0) or 0),
                    source="civitai",
                    nsfw=bool(item.get("nsfw", False)),
                    file_size_mb=round(file_size, 1),
                    uploaded_at=str(first_ver.get("createdAt", "")),
                    username=str((item.get("creator") or {}).get("username", "unknown")),
                )
            )
        return results
    except Exception as exc:
        ui_log(f"[Civitai Search] Aviso: {exc}", "WARNING")
        return []


# ============================================================
# HUGGING FACE API
# ============================================================

HF_API_BASE = "https://huggingface.co/api"

HF_SORT_MAP = {
    "rating": "likes",
    "downloads": "downloads",
    "newest": "createdAt",
    "updated": "lastModified",
}


def search_hf_loras(filters: SearchFilters) -> List[LoRASearchResult]:
    """Busca LoRAs no Hugging Face (com full=true para inspecionar arquivos .safetensors)."""
    headers = {"User-Agent": "DollyStudio/5.1"}

    query_parts: List[str] = []
    if filters.query:
        query_parts.append(filters.query.strip())
    if filters.model_family and filters.model_family in CIVITAI_FAMILY_KEYWORDS:
        query_parts.append(CIVITAI_FAMILY_KEYWORDS[filters.model_family])
    else:
        query_parts.append("wan")
    if filters.modality:
        query_parts.append(filters.modality)
    if "lora" not in " ".join(query_parts).lower():
        query_parts.append("lora")

    params: Dict[str, Any] = {
        "search": " ".join(query_parts),
        "filter": "lora",
        "sort": HF_SORT_MAP.get(filters.sort_by, "downloads"),
        "direction": "-1",
        "limit": min(max(int(filters.limit), 1), 50),
        "full": "true",
    }

    try:
        response = requests.get(f"{HF_API_BASE}/models", params=params, headers=headers, timeout=15)
        response.raise_for_status()
        data = response.json()

        results: List[LoRASearchResult] = []
        for item in data:
            siblings = item.get("siblings") or []
            st_files = [
                f for f in siblings if str(f.get("rfilename", "")).lower().endswith(".safetensors")
            ]
            if not st_files:
                continue

            tags = item.get("tags") or []
            if not filters.nsfw and "nsfw" in [str(t).lower() for t in tags]:
                continue

            card_data = item.get("cardData") or {}
            triggers: List[str] = []
            tw = card_data.get("trigger_words") or card_data.get("instance_prompt")
            if isinstance(tw, str):
                triggers = [t.strip() for t in tw.split(",") if t.strip()]
            elif isinstance(tw, list):
                triggers = [str(t).strip() for t in tw if str(t).strip()]

            base_model = card_data.get("base_model") or ""
            if isinstance(base_model, list):
                base_model = ", ".join(str(b) for b in base_model)

            model_id = item.get("modelId") or item.get("id") or ""
            chosen_st = st_files[0]
            rfilename = chosen_st["rfilename"]
            download_url = f"https://huggingface.co/{model_id}/resolve/main/{rfilename}"
            file_size = float(chosen_st.get("size", 0) or 0) / (1024 * 1024)

            previews: List[str] = []
            for f in siblings:
                rf = str(f.get("rfilename", ""))
                if rf.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                    previews.append(f"https://huggingface.co/{model_id}/resolve/main/{rf}")
                    if len(previews) >= 3:
                        break

            results.append(
                LoRASearchResult(
                    id=f"hf_{model_id.replace('/', '_')}",
                    name=model_id.split("/")[-1] or model_id,
                    description=str(card_data.get("description", ""))[:500],
                    model="HF LoRA",
                    base_model=str(base_model),
                    tags=[str(t) for t in tags],
                    trigger_words=triggers[:10],
                    download_url=download_url,
                    preview_images=previews,
                    rating=float(item.get("likes", 0) or 0),
                    download_count=int(item.get("downloads", 0) or 0),
                    source="huggingface",
                    nsfw="nsfw" in [str(t).lower() for t in tags],
                    file_size_mb=round(file_size, 1),
                    uploaded_at=str(item.get("createdAt", "")),
                    username=str(item.get("author") or model_id.split("/")[0] or "unknown"),
                )
            )
        return results
    except Exception as exc:
        ui_log(f"[HF Search] Aviso: {exc}", "WARNING")
        return []


# ============================================================
# BUSCA UNIFICADA COM CACHE
# ============================================================

_search_cache: Dict[str, Tuple[float, List[LoRASearchResult]]] = {}
_cache_lock = Lock()
CACHE_TTL = 300


def search_video_loras(filters: SearchFilters) -> List[LoRASearchResult]:
    cache_key = (
        f"{filters.query}|{filters.model_family}|{filters.modality}|"
        f"{filters.nsfw}|{filters.sort_by}|{filters.limit}|{filters.page}"
    )
    with _cache_lock:
        if cache_key in _search_cache:
            ts, cached = _search_cache[cache_key]
            if time.time() - ts < CACHE_TTL:
                return cached

    civitai_results = search_civitai_loras(filters)
    hf_results = search_hf_loras(filters)
    combined = civitai_results + hf_results

    seen = set()
    unique: List[LoRASearchResult] = []
    for r in combined:
        k = f"{r.source}:{r.name.lower().strip()}"
        if k not in seen:
            seen.add(k)
            unique.append(r)

    if filters.sort_by == "downloads":
        unique.sort(key=lambda x: (x.download_count, x.rating), reverse=True)
    else:
        unique.sort(key=lambda x: (x.rating, x.download_count), reverse=True)

    trimmed = unique[: filters.limit]
    with _cache_lock:
        _search_cache[cache_key] = (time.time(), trimmed)
    return trimmed


# ============================================================
# DOWNLOAD E REGISTRO 1-CLIQUE
# ============================================================

def download_and_register_lora(
    result: LoRASearchResult,
    target_model_key: str,
    custom_name: Optional[str] = None,
) -> Tuple[bool, str]:
    from studio_video_library import register

    target_spec = get_model_spec(target_model_key)
    if not target_spec:
        return False, f"Modelo alvo '{target_model_key}' não encontrado."
    if not result.download_url:
        return False, "URL de download indisponível neste resultado."

    lora_meta = {
        "family": target_spec.family.value,
        "base_model_hint": result.base_model,
        "compatible_modalities": [m.value for m in target_spec.modalities],
        "variant": "",
    }
    ok, msg = validate_lora_compatibility(lora_meta, target_spec.key)
    if not ok:
        ui_log(f"[LoRA Browser] Aviso de compatibilidade: {msg}", "WARNING")

    name = (custom_name or result.name).strip()
    name = re.sub(r"[^\w\s\-]", "", name).strip()
    name = re.sub(r"\s+", "_", name) or "video_lora"

    try:
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp) / f"{name}.safetensors"
            dl_url = result.download_url
            headers = {"User-Agent": "Mozilla/5.0"}
            if result.source == "civitai":
                dl_url, tok, _ = resolve_civitai_url_and_token(
                    dl_url, ENGINE.civitai_token, ENGINE.civitai_red_token
                )
                if tok:
                    headers["Authorization"] = f"Bearer {tok}"

            fetch(dl_url, tmp_path, name, headers=headers)
            if not tmp_path.exists() or tmp_path.stat().st_size == 0:
                return False, "Download falhou — arquivo vazio."

            modalidade = "Ambos"
            if target_spec.modalities == [VideoModality.T2V]:
                modalidade = "Texto"
            elif target_spec.modalities == [VideoModality.I2V]:
                modalidade = "Imagem"

            register(str(tmp_path), name, target_spec.family.value, modalidade)
            return True, f"✅ LoRA '{name}' instalada para {target_spec.display_name} ({modalidade})."
    except Exception as exc:
        return False, f"Erro ao baixar/registrar LoRA: {exc}"


# ============================================================
# GRADIO UI — LORA BROWSER TAB
# ============================================================

def build_lora_browser_tab():
    """Constrói a aba de busca e instalação 1-clique de LoRAs (Civitai + Hugging Face)."""
    with gr.Tab("🔍 LoRA Browser", id="lora_browser") as tab:
        gr.Markdown(
            "### Busca e Instalação de LoRAs (Civitai + Hugging Face)\n"
            "Pesquise adaptadores por família de modelo e clique em um card para baixar e cadastrar automaticamente."
        )

        with gr.Row():
            with gr.Column(scale=1):
                search_query = gr.Textbox(
                    label="🔍 Termo de busca",
                    placeholder="Ex.: cinematic, camera orbit, anime, lighting...",
                    lines=1,
                )
                with gr.Row():
                    model_filter = gr.Dropdown(
                        choices=[("Todas as famílias", "")] + [(f.value, f.value) for f in VideoModelFamily],
                        label="Família do Modelo",
                        value="Wan",
                    )
                    modality_filter = gr.Dropdown(
                        choices=[
                            ("Todas", ""),
                            ("Text-to-Video", "t2v"),
                            ("Image-to-Video", "i2v"),
                            ("Text+Image", "ti2v"),
                        ],
                        label="Modalidade",
                        value="",
                    )
                with gr.Row():
                    nsfw_toggle = gr.Checkbox(label="Incluir NSFW", value=False)
                    sort_by = gr.Dropdown(
                        choices=[
                            ("Mais Baixados", "downloads"),
                            ("Melhor Avaliados", "rating"),
                            ("Mais Recentes", "newest"),
                            ("Atualizados", "updated"),
                        ],
                        label="Ordenar por",
                        value="downloads",
                    )
                limit_slider = gr.Slider(6, 48, value=18, step=6, label="Resultados por página")

                search_btn = gr.Button("🔍 Buscar LoRAs", variant="primary")
                page_state = gr.State(1)
                with gr.Row():
                    prev_btn = gr.Button("◀ Anterior", size="sm")
                    next_btn = gr.Button("Próximo ▶", size="sm")
                page_info = gr.Markdown("Clique em **Buscar LoRAs** para consultar Civitai e Hugging Face.")

            with gr.Column(scale=2):
                results_table = gr.Dataframe(
                    headers=["#", "Nome", "Fonte", "Base Model", "Downloads", "MB", "Triggers"],
                    datatype=["number", "str", "str", "str", "number", "number", "str"],
                    interactive=False,
                    label="Resultados encontrados (clique numa linha ou card abaixo)",
                )
                results_gallery = gr.Gallery(
                    label="Previews visuais",
                    columns=3,
                    height=340,
                    object_fit="contain",
                    elem_id="lora-results",
                )

        with gr.Accordion("📥 Instalar LoRA Selecionada", open=True, visible=False) as install_accordion:
            install_result_data = gr.State({})
            with gr.Row():
                install_name = gr.Textbox(label="Nome na Biblioteca")
                target_model = gr.Dropdown(
                    choices=get_model_choices(),
                    value="wan22_ti2v_5b",
                    label="Associar à família do modelo",
                    interactive=True,
                )
            with gr.Row():
                install_btn = gr.Button("⬇️ Baixar e Registrar na Biblioteca", variant="primary")
                cancel_btn = gr.Button("Fechar painel")
            install_status = gr.Markdown("")
            install_info = gr.JSON(label="Ficha técnica", visible=True)

        all_results_state = gr.State([])

        def do_search(query, model_fam, modality, nsfw, sort, limit, page):
            fam = VideoModelFamily(model_fam) if model_fam in {f.value for f in VideoModelFamily} else None
            mod = modality if modality else None
            filters = SearchFilters(
                query=query or "",
                model_family=fam,
                modality=mod,
                nsfw=bool(nsfw),
                sort_by=sort or "downloads",
                limit=int(limit),
                page=int(page),
            )
            results = search_video_loras(filters)
            serialized = [asdict(r) for r in results]
            rows = [
                [
                    idx + 1,
                    r.name,
                    r.source,
                    r.base_model or "—",
                    r.download_count,
                    r.file_size_mb,
                    ", ".join(r.trigger_words[:4]) or "—",
                ]
                for idx, r in enumerate(results)
            ]
            gallery_data = [
                (r.preview_images[0], f"{idx + 1}. {r.name} ({r.source} · ⬇{r.download_count:,})")
                for idx, r in enumerate(results)
                if r.preview_images
            ]
            return (
                rows,
                gallery_data,
                serialized,
                f"Página **{page}** · **{len(results)}** LoRA(s) encontradas ({len(gallery_data)} com preview).",
            )

        def _select_by_index(idx: int, serialized_results: List[Dict[str, Any]]):
            if not serialized_results or idx < 0 or idx >= len(serialized_results):
                return gr.update(), {}, "", gr.update(), {}, ""
            r = serialized_results[idx]
            info = {
                "nome": r["name"],
                "fonte": r["source"],
                "autor": r["username"],
                "base_model": r["base_model"],
                "tamanho_mb": r["file_size_mb"],
                "triggers": r["trigger_words"],
                "tags": r["tags"][:12],
            }
            return (
                gr.update(visible=True, open=True),
                r,
                r["name"],
                gr.update(),
                info,
                f"Selecionado: **{r['name']}** (`{r['source']}`)",
            )

        def on_table_select(evt: gr.SelectData, serialized_results):
            row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else int(evt.index)
            return _select_by_index(row_idx, serialized_results)

        def on_gallery_select(evt: gr.SelectData, serialized_results):
            with_previews = [i for i, r in enumerate(serialized_results or []) if r.get("preview_images")]
            if evt.index >= len(with_previews):
                return gr.update(), {}, "", gr.update(), {}, ""
            return _select_by_index(with_previews[evt.index], serialized_results)

        def do_install(result_data: Dict[str, Any], custom_name: str, target_model_key: str):
            if not result_data:
                return "❌ Selecione uma LoRA na tabela ou galeria primeiro."
            r = LoRASearchResult(**result_data)
            _, msg = download_and_register_lora(r, target_model_key, custom_name or None)
            return msg

        def change_page(delta: int, current_page: int, query, model_fam, modality, nsfw, sort, limit):
            new_page = max(1, int(current_page) + delta)
            rows, gallery_data, serialized, info_md = do_search(
                query, model_fam, modality, nsfw, sort, limit, new_page
            )
            return rows, gallery_data, serialized, new_page, info_md

        search_inputs = [search_query, model_filter, modality_filter, nsfw_toggle, sort_by, limit_slider, page_state]
        search_btn.click(
            do_search,
            search_inputs,
            [results_table, results_gallery, all_results_state, page_info],
        )

        sel_outputs = [
            install_accordion,
            install_result_data,
            install_name,
            target_model,
            install_info,
            install_status,
        ]
        results_table.select(on_table_select, [all_results_state], sel_outputs, queue=False)
        results_gallery.select(on_gallery_select, [all_results_state], sel_outputs, queue=False)

        install_btn.click(do_install, [install_result_data, install_name, target_model], install_status)
        cancel_btn.click(lambda: gr.update(visible=False), outputs=install_accordion, queue=False)

        prev_btn.click(
            partial(change_page, -1),
            [page_state] + search_inputs[:-1],
            [results_table, results_gallery, all_results_state, page_state, page_info],
        )
        next_btn.click(
            partial(change_page, 1),
            [page_state] + search_inputs[:-1],
            [results_table, results_gallery, all_results_state, page_state, page_info],
        )

    return tab


__all__ = [
    "LoRASearchResult",
    "SearchFilters",
    "search_video_loras",
    "search_civitai_loras",
    "search_hf_loras",
    "download_and_register_lora",
    "build_lora_browser_tab",
]
