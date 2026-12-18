"""Busca de LoRAs de vídeo no Civitai e Hugging Face — integração com biblioteca."""
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from urllib.parse import urlencode, quote_plus
import gradio as gr
import requests
from threading import Lock

from studio_core import ui_log, CIVITAI_TOKEN, CIVITAI_RED_TOKEN
from studio_video_models import VideoModelFamily, validate_lora_compatibility, get_model_spec
from studio_download import fetch


# ============================================================
# DATA CLASSES
# ============================================================

@dataclass
class LoRASearchResult:
    id: str
    name: str
    description: str
    model: str  # "Wan 2.2", "CogVideoX", etc.
    base_model: str  # "Wan2.2-TI2V-5B", "CogVideoX-5b", etc.
    tags: List[str]
    trigger_words: List[str]
    download_url: str
    preview_images: List[str]
    rating: float
    download_count: int
    source: str  # "civitai" | "huggingface"
    nsfw: bool = False
    file_size_mb: float = 0
    uploaded_at: str = ""
    username: str = ""


@dataclass
class SearchFilters:
    query: str = ""
    model_family: Optional[VideoModelFamily] = None
    modality: Optional[str] = None  # "t2v", "i2v", "ti2v"
    nsfw: bool = False
    sort_by: str = "rating"  # "rating", "downloads", "newest", "updated"
    limit: int = 20
    page: int = 1


# ============================================================
# CIVITAI API
# ============================================================

CIVITAI_BASE = "https://civitai.com/api/v1"
CIVITAI_HEADERS = {"User-Agent": "DollyStudio/4.0"}

def _get_civitai_token() -> str:
    from studio_core import ENGINE
    return getattr(ENGINE, "civitai_token", "") or CIVITAI_TOKEN


def search_civitai_loras(filters: SearchFilters) -> List[LoRASearchResult]:
    """Busca LoRAs de vídeo no Civitai."""
    token = _get_civitai_token()
    headers = CIVITAI_HEADERS.copy()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    
    params = {
        "types": "LORA",
        "sort": filters.sort_by,
        "limit": min(filters.limit, 100),
        "page": filters.page,
        "nsfw": "true" if filters.nsfw else "false",
    }
    
    if filters.query:
        params["query"] = filters.query
    
    # Mapear família para tags do Civitai
    tag_map = {
        VideoModelFamily.WAN: "wan",
        VideoModelFamily.COGVIDEO: "cogvideox",
        VideoModelFamily.LTX: "ltx",
        VideoModelFamily.HUNYUAN: "hunyuan",
        VideoModelFamily.KREA: "krea",
        VideoModelFamily.MINIMAX: "minimax",
    }
    
    if filters.model_family and filters.model_family in tag_map:
        params["tag"] = tag_map[filters.model_family]
    
    if filters.modality:
        params["tag"] = (params.get("tag", "") + f",{filters.modality}").strip(",")
    
    url = f"{CIVITAI_BASE}/models"
    try:
        response = requests.get(url, params=params, headers=headers, timeout=15)
        response.raise_for_status()
        data = response.json()
        
        results = []
        for item in data.get("items", []):
            # Verificar se é realmente vídeo
            model_type = item.get("modelType", "").lower()
            if "video" not in model_type and "animation" not in model_type:
                continue
            
            # Extrair trigger words
            triggers = []
            for version in item.get("modelVersions", []):
                for trained_word in version.get("trainedWords", []):
                    if trained_word not in triggers:
                        triggers.append(trained_word)
            
            # Base model
            base_model = ""
            for version in item.get("modelVersions", []):
                base_model = version.get("baseModel", "")
                if base_model:
                    break
            
            # Download URL (primeira versão)
            download_url = ""
            file_size = 0
            for version in item.get("modelVersions", []):
                for file in version.get("files", []):
                    if file.get("type") == "Model" and file.get("name", "").endswith(".safetensors"):
                        download_url = file.get("downloadUrl", "")
                        file_size = file.get("sizeKB", 0) / 1024
                        break
                if download_url:
                    break
            
            # Preview images
            previews = []
            for version in item.get("modelVersions", []):
                for img in version.get("images", []):
                    if img.get("type") == "image":
                        previews.append(img.get("url", ""))
                        if len(previews) >= 3:
                            break
                if len(previews) >= 3:
                    break
            
            results.append(LoRASearchResult(
                id=f"civitai_{item['id']}",
                name=item.get("name", "Unknown"),
                description=item.get("description", "")[:500],
                model=item.get("type", "Unknown"),
                base_model=base_model,
                tags=[t.get("name", "") for t in item.get("tags", [])],
                trigger_words=triggers[:10],
                download_url=download_url,
                preview_images=previews,
                rating=item.get("stats", {}).get("rating", 0),
                download_count=item.get("stats", {}).get("downloadCount", 0),
                source="civitai",
                nsfw=item.get("nsfw", False),
                file_size_mb=file_size,
                uploaded_at=item.get("createdAt", ""),
                username=item.get("creator", {}).get("username", "unknown"),
            ))
        return results
    except Exception as e:
        ui_log(f"[Civitai Search] Erro: {e}", "WARNING")
        return []


# ============================================================
# HUGGING FACE API
# ============================================================

HF_API_BASE = "https://huggingface.co/api"

def search_hf_loras(filters: SearchFilters) -> List[LoRASearchResult]:
    """Busca LoRAs de vídeo no Hugging Face."""
    headers = {"User-Agent": "DollyStudio/4.0"}
    
    # Construir query
    query_parts = ["library:diffusers"]
    if filters.query:
        query_parts.append(filters.query)
    
    family_tags = {
        VideoModelFamily.WAN: "wan",
        VideoModelFamily.COGVIDEO: "cogvideox", 
        VideoModelFamily.LTX: "ltx",
        VideoModelFamily.HUNYUAN: "hunyuan",
    }
    
    if filters.model_family and filters.model_family in family_tags:
        query_parts.append(family_tags[filters.model_family])
    
    if filters.modality:
        query_parts.append(filters.modality)
    
    query_parts.append("video")
    query = " ".join(query_parts)
    
    params = {
        "search": query,
        "filter": "lora",
        "sort": filters.sort_by,
        "limit": min(filters.limit, 50),
        "page": filters.page - 1,
    }
    
    try:
        response = requests.get(
            f"{HF_API_BASE}/models",
            params=params,
            headers=headers,
            timeout=15,
        )
        response.raise_for_status()
        data = response.json()
        
        results = []
        for item in data:
            # Verificar se tem arquivo .safetensors
            has_safetensors = any(
                f.get("rfilename", "").endswith(".safetensors")
                for f in item.get("siblings", [])
            )
            if not has_safetensors:
                continue
            
            # Extrair tags
            tags = item.get("tags", [])
            card_data = item.get("cardData", {})
            
            # Trigger words do model card
            triggers = []
            if "trigger_words" in card_data:
                tw = card_data["trigger_words"]
                if isinstance(tw, str):
                    triggers = [t.strip() for t in tw.split(",")]
                elif isinstance(tw, list):
                    triggers = tw
            
            # Base model
            base_model = card_data.get("base_model", "") or ""
            
            # Download URL
            download_url = ""
            file_size = 0
            for f in item.get("siblings", []):
                if f.get("rfilename", "").endswith(".safetensors"):
                    download_url = f"https://huggingface.co/{item['modelId']}/resolve/main/{f['rfilename']}"
                    file_size = f.get("size", 0) / (1024 * 1024)
                    break
            
            # Preview images
            previews = []
            for f in item.get("siblings", []):
                if f.get("rfilename", "").lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                    previews.append(f"https://huggingface.co/{item['modelId']}/resolve/main/{f['rfilename']}")
                    if len(previews) >= 3:
                        break
            
            results.append(LoRASearchResult(
                id=f"hf_{item['modelId'].replace('/', '_')}",
                name=item.get("modelId", "").split("/")[-1],
                description=card_data.get("description", "")[:500] if card_data else "",
                model="Video LoRA",
                base_model=base_model,
                tags=tags,
                trigger_words=triggers[:10],
                download_url=download_url,
                preview_images=previews,
                rating=item.get("likes", 0) / 100,  # Normalizar
                download_count=item.get("downloads", 0),
                source="huggingface",
                nsfw="nsfw" in tags,
                file_size_mb=file_size,
                uploaded_at=item.get("createdAt", ""),
                username=item.get("author", "unknown"),
            ))
        return results
    except Exception as e:
        ui_log(f"[HF Search] Erro: {e}", "WARNING")
        return []


# ============================================================
# BUSCA UNIFICADA
# ============================================================

_search_cache: Dict[str, Tuple[float, List[LoRASearchResult]]] = {}
_cache_lock = Lock()
CACHE_TTL = 300  # 5 minutos


def search_video_loras(filters: SearchFilters) -> List[LoRASearchResult]:
    """Busca unificada no Civitai + Hugging Face com cache."""
    cache_key = f"{filters.query}|{filters.model_family}|{filters.modality}|{filters.nsfw}|{filters.sort_by}|{filters.limit}|{filters.page}"
    
    with _cache_lock:
        if cache_key in _search_cache:
            timestamp, cached = _search_cache[cache_key]
            if time.time() - timestamp < CACHE_TTL:
                return cached
    
    all_results = []
    
    # Buscar em paralelo (sequencial por simplicidade, pode usar ThreadPool)
    civitai_results = search_civitai_loras(filters)
    hf_results = search_hf_loras(filters)
    
    all_results.extend(civitai_results)
    all_results.extend(hf_results)
    
    # Deduplicar por nome similar
    seen = set()
    unique = []
    for r in all_results:
        key = r.name.lower().replace(" ", "_")
        if key not in seen:
            seen.add(key)
            unique.append(r)
    
    # Ordenar por rating/downloads
    unique.sort(key=lambda x: (x.rating, x.download_count), reverse=True)
    
    with _cache_lock:
        _search_cache[cache_key] = (time.time(), unique)
    
    return unique[:filters.limit]


# ============================================================
# DOWNLOAD E REGISTRO
# ============================================================

def download_and_register_lora(
    result: LoRASearchResult,
    target_model_key: str,
    custom_name: Optional[str] = None,
) -> Tuple[bool, str]:
    """
    Baixa LoRA do resultado de busca e registra na biblioteca.
    Retorna (sucesso, mensagem).
    """
    from studio_video_library import register, directory
    from studio_library import LIBRARY
    from studio_video_models import get_model_spec
    import hashlib
    import shutil
    from tempfile import TemporaryDirectory
    
    target_spec = get_model_spec(target_model_key)
    if not target_spec:
        return False, f"Modelo alvo '{target_model_key}' não encontrado."
    
    # Validar compatibilidade
    lora_meta = {
        "family": target_spec.family.value,
        "base_model_hint": result.base_model,
        "compatible_modalities": [m.value for m in target_spec.modalities],
        "variant": target_spec.key.split("_")[-1] if "_" in target_spec.key else "",
    }
    
    ok, msg = validate_lora_compatibility(lora_meta, target_model_key)
    if not ok:
        return False, f"Incompatível: {msg}"
    
    # Baixar
    if not result.download_url:
        return False, "URL de download não disponível."
    
    name = custom_name or result.name
    name = re.sub(r"[^\w\s\-]", "", name).strip()
    name = re.sub(r"\s+", "_", name)
    
    try:
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp) / "lora.safetensors"
            
            # Headers para Civitai
            headers = {}
            if result.source == "civitai":
                token = _get_civitai_token()
                if token:
                    headers["Authorization"] = f"Bearer {token}"
            
            fetch(result.download_url, tmp_path, name, headers=headers)
            
            # Validar arquivo
            if not tmp_path.exists() or tmp_path.stat().st_size == 0:
                return False, "Download falhou - arquivo vazio."
            
            # Verificar se é LoRA válido
            from safetensors import safe_open
            try:
                with safe_open(str(tmp_path), framework="pt", device="cpu") as f:
                    keys = list(f.keys())
                    if not any("lora" in k.lower() for k in keys):
                        return False, "Arquivo não parece ser um LoRA válido."
            except Exception as e:
                return False, f"Arquivo inválido: {e}"
            
            # Calcular SHA256
            with tmp_path.open("rb") as f:
                sha = hashlib.file_digest(f, "sha256").hexdigest()
            
            # Copiar para diretório da biblioteca
            dest_dir = directory()
            dest = dest_dir / f"{sha}.safetensors"
            if not dest.exists():
                shutil.copy2(tmp_path, dest)
            
            # Registrar
            modalidade = "Ambos"
            if target_spec.modalities == [VideoModelFamily.T2V]:
                modalidade = "Texto"
            elif target_spec.modalities == [VideoModelFamily.I2V]:
                modalidade = "Imagem"
            
            register(str(dest), name, target_spec.family.value, modalidade)
            
            return True, f"✅ LoRA '{name}' registrada com sucesso para {target_spec.display_name} ({modalidade})"
            
    except Exception as e:
        return False, f"Erro ao baixar/registrar: {e}"


# ============================================================
# GRADIO UI - LOORA BROWSER
# ============================================================

def build_lora_browser_tab():
    """Constrói aba completa de busca e instalação de LoRAs."""
    from studio_video_models import get_model_choices, VideoModelFamily, VideoModality
    
    with gr.Tab("🔍 LoRA Browser") as tab:
        gr.Markdown("""
        # Busca e Instalação de LoRAs de Vídeo
        Busca no **Civitai** e **Hugging Face** com filtros por modelo, modalidade e tags.
        Clique em **Instalar** para baixar e registrar automaticamente na biblioteca.
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                # Filtros
                search_query = gr.Textbox(
                    label="🔍 Busca",
                    placeholder="ex: cinematic, anime, motion blur, style...",
                    lines=1,
                )
                with gr.Row():
                    model_filter = gr.Dropdown(
                        choices=[(f.value, f.value) for f in VideoModelFamily],
                        label="Modelo/ Família",
                        value="",
                        allow_custom_value=True,
                    )
                    modality_filter = gr.Dropdown(
                        choices=[("", "Todas"), ("t2v", "Text-to-Video"), ("i2v", "Image-to-Video"), ("ti2v", "Text+Image")],
                        label="Modalidade",
                        value="",
                    )
                with gr.Row():
                    nsfw_toggle = gr.Checkbox(label="Incluir NSFW", value=False)
                    sort_by = gr.Dropdown(
                        choices=[("rating", "Avaliação"), ("downloads", "Downloads"), ("newest", "Mais Recentes"), ("updated", "Atualizados")],
                        label="Ordenar por",
                        value="rating",
                    )
                    limit_slider = gr.Slider(5, 50, value=20, step=5, label="Resultados por página")
                
                search_btn = gr.Button("🔍 Buscar", variant="primary", scale=2)
                page_state = gr.State(1)
                with gr.Row():
                    prev_btn = gr.Button("◀ Anterior", size="sm")
                    next_btn = gr.Button("Próximo ▶", size="sm")
                page_info = gr.Markdown("Página 1")
            
            with gr.Column(scale=2):
                results_gallery = gr.Gallery(
                    label="Resultados",
                    columns=3,
                    rows=4,
                    height=500,
                    object_fit="contain",
                    show_label=True,
                    elem_id="lora-results",
                )
        
        # Área de instalação (preenchida ao clicar em resultado)
        with gr.Accordion("📥 Instalar LoRA Selecionada", open=False, visible=False) as install_accordion:
            install_result_id = gr.State("")
            install_result_data = gr.State({})
            with gr.Row():
                install_name = gr.Textbox(label="Nome personalizado (opcional)", placeholder="Deixe vazio para usar o nome original")
                target_model = gr.Dropdown(
                    choices=get_model_choices(),
                    label="Modelo alvo",
                    interactive=True,
                )
            with gr.Row():
                install_btn = gr.Button("⬇️ Baixar e Registrar", variant="primary")
                cancel_btn = gr.Button("Cancelar")
            install_status = gr.Markdown("")
            install_preview = gr.Gallery(label="Previews", columns=3, height=150)
            install_info = gr.JSON(label="Detalhes", visible=False)
        
        # Estado para paginação
        all_results_state = gr.State([])
        
        # Handlers
        def do_search(query, model_fam, modality, nsfw, sort, limit, page):
            from studio_video_models import VideoModelFamily
            fam = VideoModelFamily(model_fam) if model_fam else None
            mod = modality if modality else None
            
            filters = SearchFilters(
                query=query,
                model_family=fam,
                modality=mod,
                nsfw=nsfw,
                sort_by=sort,
                limit=limit,
                page=page,
            )
            
            results = search_video_loras(filters)
            
            # Preparar dados para gallery
            gallery_data = []
            for r in results:
                preview = r.preview_images[0] if r.preview_images else None
                caption = f"**{r.name}**\n{r.model} | {r.base_model}\n⭐ {r.rating:.1f} | ⬇ {r.download_count:,}\nTags: {', '.join(r.tags[:5])}"
                gallery_data.append((preview, caption) if preview else (None, caption))
            
            return gallery_data, results, f"Página {page} · {len(results)} resultados"
        
        def on_gallery_select(evt: gr.SelectData, results):
            if evt.index >= len(results):
                return
            r = results[evt.index]
            # Preencher área de instalação
            preview_imgs = r.preview_images if r.preview_images else [None]
            info = {
                "name": r.name,
                "model": r.model,
                "base_model": r.base_model,
                "tags": r.tags,
                "triggers": r.trigger_words,
                "size_mb": r.file_size_mb,
                "source": r.source,
                "nsfw": r.nsfw,
            }
            return (
                gr.update(visible=True),
                r.id,
                r.__dict__,
                r.name,
                gr.update(),
                preview_imgs,
                info,
                "",
            )
        
        def do_install(result_id, result_data, custom_name, target_model_key):
            if not result_data:
                return "❌ Nenhuma LoRA selecionada."
            
            # Reconstruir objeto
            r = LoRASearchResult(**result_data)
            success, msg = download_and_register_lora(r, target_model_key, custom_name or None)
            return msg
        
        def change_page(delta, current_page, query, model_fam, modality, nsfw, sort, limit):
            new_page = max(1, current_page + delta)
            gallery_data, results, page_info = do_search(query, model_fam, modality, nsfw, sort, limit, new_page)
            return gallery_data, results, new_page, page_info
        
        # Conectar eventos
        search_inputs = [search_query, model_filter, modality_filter, nsfw_toggle, sort_by, limit_slider, page_state]
        search_btn.click(do_search, search_inputs, [results_gallery, all_results_state, page_info])
        
        results_gallery.select(on_gallery_select, [all_results_state], 
            [install_accordion, install_result_id, install_result_data, install_name, target_model, install_preview, install_info, install_status])
        
        install_btn.click(do_install, [install_result_id, install_result_data, install_name, target_model], install_status)
        cancel_btn.click(lambda: gr.update(visible=False), outputs=install_accordion)
        
        prev_btn.click(change_page, [-1, page_state] + search_inputs[:-1], [results_gallery, all_results_state, page_state, page_info])
        next_btn.click(change_page, [1, page_state] + search_inputs[:-1], [results_gallery, all_results_state, page_state, page_info])
        
        # Busca inicial
        tab.select(lambda: do_search("", "", "", False, "rating", 20, 1), outputs=[results_gallery, all_results_state, page_info])
    
    return tab


# ============================================================
# EXPORTS
# ============================================================

__all__ = [
    "LoRASearchResult",
    "SearchFilters",
    "search_video_loras",
    "search_civitai_loras",
    "search_hf_loras",
    "download_and_register_lora",
    "build_lora_browser_tab",
]