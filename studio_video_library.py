"""Biblioteca de LoRAs de vídeo — registro, validação, importação, busca."""
import hashlib
import re
import shutil
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import gradio as gr
from safetensors import safe_open

from studio_core import weights_root, ui_log, ENGINE
from studio_library import LIBRARY
from studio_video_models import (
    VIDEO_MODELS, VideoModelFamily, VideoModality,
    get_model_spec, validate_lora_compatibility,
)
from studio_download import fetch
from studio_video_search import search_video_loras, SearchFilters, download_and_register_lora, build_lora_browser_tab


# ============================================================
# DIRETÓRIOS
# ============================================================

def directory() -> Path:
    folder = Path(weights_root()) / "video_loras"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


# ============================================================
# ESCOLHAS PARA UI
# ============================================================

def choices(model: Optional[str] = None, mode: Optional[str] = None) -> List[str]:
    return [
        key for key, row in LIBRARY.video_loras.items()
        if (not model or row["model"] == model) and (not mode or row["mode"] in ("Ambos", mode))
    ]


def get_choices_for_model(model_key: str, modality: str) -> List[Tuple[str, str]]:
    """Retorna LoRAs compatíveis para dropdown."""
    spec = get_model_spec(model_key)
    if not spec:
        return []
    
    results = []
    for key, row in LIBRARY.video_loras.items():
        if row["model"] != spec.family.value:
            continue
        if modality not in ("Ambos", row["mode"]):
            continue
        results.append((f"{key} [{row['mode']}]", key))
    return results


# ============================================================
# REGISTRO E VALIDAÇÃO
# ============================================================

def register(file_path: str, name: str, model_family: str, mode: str) -> Tuple[Any, str]:
    """Registra LoRA de vídeo na biblioteca após validação."""
    if not file_path or model_family not in [f.value for f in VideoModelFamily] or mode not in ["Texto", "Imagem", "Ambos"]:
        raise gr.Error("Envie um LoRA e indique o modelo e a modalidade.")
    
    # Validar modalidade
    spec = get_model_spec(list(VIDEO_MODELS.keys())[0])  # placeholder
    model_fam = VideoModelFamily(model_family)
    if mode != "Ambos":
        # Verificar se algum modelo dessa família suporta a modalidade
        has_modality = False
        for m in VIDEO_MODELS.values():
            if m.family == model_fam and mode.lower() in [mod.value for mod in m.modalities]:
                has_modality = True
                break
        if not has_modality:
            raise gr.Error(f"Nenhum modelo {model_family} suporta modalidade '{mode}'.")
    
    path = Path(file_path)
    name = (name or path.stem).strip()
    if not name:
        raise gr.Error("Nome inválido.")
    
    # Validar arquivo LoRA
    try:
        with safe_open(str(path), framework="pt", device="cpu") as tensors:
            keys = list(tensors.keys())
            metadata = tensors.metadata() or {}
        
        # Verificar se tem estrutura de LoRA
        has_lora = any("lora" in k.lower() for k in keys)
        has_sdxl = any(k.startswith(("lora_unet_", "unet.", "lora_te", "text_encoder_2.")) for k in keys)
        
        if not has_lora:
            raise gr.Error("Arquivo sem estrutura LoRA reconhecida.")
        
        # Detectar família do arquivo
        detected_family = _detect_video_lora_family(keys, metadata)
        if detected_family and detected_family != model_family:
            ui_log(f"[LoRA] Família detectada ({detected_family}) difere da selecionada ({model_family})", "WARNING")
    
    except Exception as e:
        raise gr.Error(f"Erro ao validar LoRA: {e}")
    
    # SHA256
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    
    # Copiar para diretório
    dest = directory() / f"{sha}.safetensors"
    if not dest.exists() or dest.stat().st_size != path.stat().st_size:
        part = dest.with_suffix(".part")
        shutil.copyfile(path, part)
        part.replace(dest)
    
    # Registrar
    LIBRARY.video_loras[name] = dict(
        type="video",
        model=model_family,
        mode=mode,
        sha=sha,
        base_hint=metadata.get("ss_sd_model_name", "") or metadata.get("modelspec.base_model", ""),
        trigger_words=", ".join(_extract_trigger_words(metadata)),
    )
    LIBRARY.save()
    
    return gr.update(choices=choices(), value=name), f"Salvo · {name} · {model_family} · {mode}"


def _detect_video_lora_family(keys: List[str], metadata: Dict) -> Optional[str]:
    """Detecta família do LoRA de vídeo pelas chaves."""
    joined = " ".join(keys).lower()
    
    # Wan: transformer_blocks, patch_embed, time_embed
    if any(k in joined for k in ("transformer_blocks", "patch_embed", "time_embed", "wan")):
        return "Wan 2.2"
    
    # CogVideoX: transformer_blocks, patch_embed, norm_out
    if any(k in joined for k in ("cogvideo", "cog_video")):
        return "CogVideoX"
    
    # LTX: transformer_blocks, cap_embedder
    if any(k in joined for k in ("ltx", "cap_embedder")):
        return "LTX Video"
    
    # Hunyuan: double_stream_blocks, single_stream_blocks
    if any(k in joined for k in ("double_stream_blocks", "single_stream_blocks", "hunyuan")):
        return "HunyuanVideo"
    
    # Metadata fallback
    base_model = metadata.get("ss_sd_model_name", "") or metadata.get("modelspec.base_model", "")
    if "wan" in base_model.lower():
        return "Wan 2.2"
    if "cogvideo" in base_model.lower() or "cog_video" in base_model.lower():
        return "CogVideoX"
    if "ltx" in base_model.lower():
        return "LTX Video"
    if "hunyuan" in base_model.lower():
        return "HunyuanVideo"
    
    return None


def _extract_trigger_words(metadata: Dict) -> List[str]:
    """Extrai trigger words dos metadados."""
    triggers = []
    for key in ("modelspec.trigger_words", "ss_trigger_words", "trigger_words", "trigger_word"):
        raw = metadata.get(key)
        if raw:
            for item in str(raw).split(","):
                t = item.strip()
                if t and t not in triggers:
                    triggers.append(t)
    return triggers[:10]


def forget(name: str) -> Tuple[Any, str]:
    """Remove cadastro (mantém arquivo em disco)."""
    if name in LIBRARY.video_loras:
        del LIBRARY.video_loras[name]
        LIBRARY.save()
    return gr.update(choices=choices(), value=None), "Cadastro removido. Arquivo em disco preservado."


# ============================================================
# RESOLUÇÃO PARA PIPELINE
# ============================================================

def resolve_loras(model_key: str, image_mode: bool, slots: List[Tuple[str, float]]) -> Tuple[Tuple[str, float, str], ...]:
    """Resolve nomes de LoRA para caminhos completos com validação."""
    modality = "Imagem" if image_mode else "Texto"
    result = []
    
    for key, weight in slots:
        if not key or not weight:
            continue
        if key not in choices(model_key, modality):
            raise gr.Error(f"{key} incompatível com {model_key} / {modality}.")
        
        path = directory() / f"{LIBRARY.video_loras[key]['sha']}.safetensors"
        if not path.is_file():
            raise gr.Error(f"Pesos ausentes para {key}. Cadastre novamente na Biblioteca.")
        
        result.append((str(path), float(weight), key))
    
    return tuple(result)


# ============================================================
# IMPORTAÇÃO DE URL (Civitai / HF)
# ============================================================

def import_video_lora(file, url: str, name: str, model_family: str, mode: str) -> Tuple[Any, str]:
    """Importa LoRA de URL ou arquivo e registra."""
    url = url.strip() if url else ""
    
    if not url:
        return register(file, name, model_family, mode)
    
    if file:
        raise gr.Error("Use arquivo ou link, um por vez.")
    
    # Validar URL
    from urllib.parse import urlparse
    from studio_core import normalize_download, resolve_civitai_url_and_token
    
    url = normalize_download(url)
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in (
        "huggingface.co", "civitai.com", "civitai.red", "www.civitai.com", "www.civitai.red"
    ):
        raise gr.Error("Informe link HTTPS direto do Hugging Face ou Civitai.")
    
    if not name.strip():
        raise gr.Error("Dê um nome ao LoRA.")
    
    # Resolver token Civitai
    url, _, _ = resolve_civitai_url_and_token(url, ENGINE.civitai_token, ENGINE.civitai_red_token)
    
    # Baixar para temp e registrar
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / "adapter.safetensors"
        fetch(url, tmp_path, "LoRA de vídeo")
        return register(str(tmp_path), name, model_family, mode)


# ============================================================
# PAINEL DE BIBLIOTECA (UI)
# ============================================================

def library_panel(queue) -> Tuple[Any, Any, Any]:
    """Painel de gerenciamento de LoRAs de vídeo na aba Biblioteca."""
    from studio_video_models import get_model_choices
    
    with gr.Accordion("🎬 Vídeo · Modelos e LoRAs", open=False):
        gr.Markdown("""
        **Modelos suportados:** Wan 2.2 (5B/14B), CogVideoX (2B/5B), LTX Video, HunyuanVideo, Krea 2, MiniMax H3
        
        **Como usar:**
        1. Selecione a família do modelo alvo
        2. Escolha modalidade (Texto/Imagem/Ambos)
        3. Faça upload do `.safetensors` OU cole link direto (Civitai/HF)
        4. Clique em "Salvar LoRA de vídeo"
        
        O LoRA será validado e registrado. Use na Aba Vídeo → LoRAs.
        """)
        
        with gr.Row():
            family = gr.Dropdown(
                choices=[(f.value, f.value) for f in VideoModelFamily],
                label="Família do Modelo",
                value="Wan 2.2",
            )
            mode = gr.Dropdown(
                choices=["Ambos", "Texto", "Imagem"],
                label="Entrada compatível",
                value="Ambos",
            )
            name = gr.Textbox(label="Nome personalizado (opcional)", placeholder="Deixe vazio para usar nome do arquivo")
        
        url = gr.Textbox(
            label="Link direto (Civitai ou Hugging Face)",
            placeholder="https://huggingface.co/user/model/resolve/main/adapter.safetensors",
        )
        file = gr.File(label="Ou arquivo .safetensors", file_types=[".safetensors"])
        
        with gr.Row():
            add = gr.Button("💾 Salvar LoRA de vídeo", variant="primary")
            entry = gr.Dropdown(choices=choices(), value=None, label="Cadastrados", interactive=True)
            remove = gr.Button("🗑️ Remover cadastro")
        
        status = gr.Markdown()
        
        saved = add.click(import_video_lora, [file, url, name, family, mode], [entry, status], **queue)
        removed = remove.click(forget, entry, [entry, status], **queue)
        
        return entry, saved, removed


# ============================================================
# EXPORTS
# ============================================================

__all__ = [
    "directory",
    "choices",
    "get_choices_for_model",
    "register",
    "forget",
    "resolve_loras",
    "import_video_lora",
    "library_panel",
    "_detect_video_lora_family",
    "_extract_trigger_words",
]