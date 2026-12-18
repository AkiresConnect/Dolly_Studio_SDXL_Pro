"""Biblioteca de LoRAs de vídeo — registro, validação, importação e resolução por família/modalidade."""
import hashlib
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import gradio as gr
from safetensors import safe_open

from studio_core import ENGINE, normalize_download, resolve_civitai_url_and_token, ui_log, weights_root
from studio_download import fetch
from studio_library import LIBRARY
from studio_video_models import (
    VIDEO_MODELS,
    VideoModality,
    VideoModelFamily,
    get_model_spec,
    resolve_model_key,
)

FAMILY_ALIASES: Dict[str, str] = {
    "Wan 2.2": VideoModelFamily.WAN.value,
    "Wan 2.1": VideoModelFamily.WAN.value,
    "Wan": VideoModelFamily.WAN.value,
    "LTX": VideoModelFamily.LTX.value,
    "LTX Video": VideoModelFamily.LTX.value,
    "Hunyuan": VideoModelFamily.HUNYUAN.value,
    "HunyuanVideo": VideoModelFamily.HUNYUAN.value,
}

MODE_TO_MODALITIES: Dict[str, Tuple[VideoModality, ...]] = {
    "Texto": (VideoModality.T2V, VideoModality.TI2V),
    "Imagem": (VideoModality.I2V, VideoModality.TI2V),
    "Ambos": (VideoModality.T2V, VideoModality.I2V, VideoModality.TI2V),
}


def _normalize_family_name(model_or_family: Optional[str]) -> Optional[str]:
    if not model_or_family:
        return None
    spec = get_model_spec(resolve_model_key(model_or_family))
    if spec is not None:
        return spec.family.value
    return FAMILY_ALIASES.get(model_or_family, model_or_family)


def directory() -> Path:
    folder = Path(weights_root()) / "video_loras"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def choices(model: Optional[str] = None, mode: Optional[str] = None) -> List[str]:
    """Lista chaves de LoRAs de vídeo compatíveis com o modelo/família e modalidade."""
    target_family = _normalize_family_name(model)
    result: List[str] = []
    for key, row in LIBRARY.video_loras.items():
        row_family = _normalize_family_name(row.get("model"))
        if target_family and row_family != target_family:
            continue
        if mode and row.get("mode") not in ("Ambos", mode):
            continue
        result.append(key)
    return result


def get_choices_for_model(model_key: str, modality: str) -> List[Tuple[str, str]]:
    """Retorna lista de (rótulo, chave) para Dropdowns de LoRA de vídeo."""
    matched_keys = choices(model_key, modality)
    return [(f"{k} [{LIBRARY.video_loras[k].get('mode', 'Ambos')}]", k) for k in matched_keys]


def _detect_video_lora_family(keys: List[str], metadata: Dict[str, Any]) -> Optional[str]:
    joined = " ".join(keys).lower()
    base_model = (
        metadata.get("ss_sd_model_name", "")
        or metadata.get("modelspec.base_model", "")
        or metadata.get("ss_base_model_version", "")
    ).lower()
    combined = f"{joined} {base_model}"

    if "cogvideo" in combined or "cog_video" in combined:
        return VideoModelFamily.COGVIDEO.value
    if "ltx" in combined or "cap_embedder" in joined:
        return VideoModelFamily.LTX.value
    if "hunyuan" in combined or ("double_stream_blocks" in joined and "single_stream_blocks" in joined):
        return VideoModelFamily.HUNYUAN.value
    if "flux" in base_model:
        return VideoModelFamily.FLUX.value
    if "qwen" in base_model:
        return VideoModelFamily.QWEN.value
    if "z-image" in base_model or "zimage" in base_model:
        return VideoModelFamily.ZIMAGE.value
    if any(k in joined for k in ("transformer_blocks", "patch_embed", "time_embed", "blocks.")) or "wan" in combined:
        return VideoModelFamily.WAN.value
    return None


def _extract_trigger_words(metadata: Dict[str, Any]) -> List[str]:
    triggers: List[str] = []
    for key in ("modelspec.trigger_words", "ss_trigger_words", "trigger_words", "trigger_word"):
        raw = metadata.get(key)
        if raw:
            for item in str(raw).split(","):
                t = item.strip()
                if t and t not in triggers:
                    triggers.append(t)
    return triggers[:10]


def register(file_path: Any, name: str, model_family: str, mode: str) -> Tuple[Any, str]:
    """Valida e registra um LoRA de vídeo na biblioteca persistente."""
    fpath = file_path.name if hasattr(file_path, "name") else (str(file_path) if file_path else "")
    norm_family = _normalize_family_name(model_family)
    valid_families = {f.value for f in VideoModelFamily}

    if not fpath or norm_family not in valid_families or mode not in ("Texto", "Imagem", "Ambos"):
        raise gr.Error("Envie um arquivo .safetensors e indique a família do modelo e a modalidade.")

    model_fam = VideoModelFamily(norm_family)
    if mode != "Ambos":
        wanted_mods = MODE_TO_MODALITIES[mode]
        has_modality = any(
            m.family == model_fam and any(mod in m.modalities for mod in wanted_mods)
            for m in VIDEO_MODELS.values()
        )
        if not has_modality:
            raise gr.Error(f"Nenhum modelo da família {norm_family} suporta a modalidade '{mode}'.")

    path = Path(fpath)
    clean_name = (name or path.stem).strip()
    if not clean_name:
        raise gr.Error("Nome inválido para o LoRA.")

    try:
        with safe_open(str(path), framework="pt", device="cpu") as tensors:
            keys = list(tensors.keys())
            metadata = tensors.metadata() or {}
    except Exception as exc:
        raise gr.Error(f"Erro ao abrir .safetensors: {exc}")

    has_lora = any("lora" in k.lower() for k in keys)
    if not has_lora:
        raise gr.Error("Arquivo sem estrutura LoRA reconhecida.")

    detected_family = _detect_video_lora_family(keys, metadata)
    if detected_family and detected_family != norm_family:
        ui_log(
            f"[LoRA Vídeo] Família detectada ({detected_family}) difere da selecionada ({norm_family}). Mantida seleção do usuário.",
            "WARNING",
        )

    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()

    dest = directory() / f"{sha}.safetensors"
    if not dest.exists() or dest.stat().st_size != path.stat().st_size:
        part = dest.with_suffix(".part")
        shutil.copyfile(path, part)
        part.replace(dest)

    LIBRARY.video_loras[clean_name] = dict(
        type="video",
        model=norm_family,
        mode=mode,
        sha=sha,
        base_hint=metadata.get("ss_sd_model_name", "") or metadata.get("modelspec.base_model", ""),
        trigger_words=", ".join(_extract_trigger_words(metadata)),
    )
    LIBRARY.save()
    return gr.update(choices=choices(), value=clean_name), f"✅ Salvo · {clean_name} · {norm_family} · {mode}"


def forget(name: str) -> Tuple[Any, str]:
    if name in LIBRARY.video_loras:
        del LIBRARY.video_loras[name]
        LIBRARY.save()
        return gr.update(choices=choices(), value=None), "Cadastro removido (arquivo em disco preservado)."
    return gr.update(choices=choices(), value=None), "Selecione um LoRA cadastrado para remover."


def resolve_loras(
    model_key: str, image_mode: bool, slots: List[Tuple[Optional[str], float]]
) -> Tuple[Tuple[str, float, str], ...]:
    """Resolve nomes de LoRAs selecionados na UI para tuplas (caminho, peso, nome)."""
    modality = "Imagem" if image_mode else "Texto"
    compatible = set(choices(model_key, modality))
    result: List[Tuple[str, float, str]] = []

    for key, weight in slots:
        if not key or key == "none" or not weight or float(weight) <= 0:
            continue
        if key not in compatible:
            raise gr.Error(f"LoRA '{key}' incompatível com {model_key} ({modality}).")
        sha = LIBRARY.video_loras[key]["sha"]
        path = directory() / f"{sha}.safetensors"
        if not path.is_file():
            raise gr.Error(f"Pesos ausentes em disco para '{key}'. Cadastre o arquivo novamente na Biblioteca.")
        result.append((str(path), float(weight), key))

    return tuple(result)


def import_video_lora(file: Any, url: str, name: str, model_family: str, mode: str) -> Tuple[Any, str]:
    """Importa LoRA de vídeo por upload local ou URL direta (Civitai / Hugging Face)."""
    url_clean = (url or "").strip()
    if not url_clean:
        return register(file, name, model_family, mode)
    if file is not None:
        raise gr.Error("Use arquivo local OU link direto, apenas um por vez.")

    url_clean = normalize_download(url_clean)
    parsed = urlparse(url_clean)
    if parsed.scheme != "https" or parsed.hostname not in (
        "huggingface.co",
        "civitai.com",
        "civitai.red",
        "www.civitai.com",
        "www.civitai.red",
    ):
        raise gr.Error("Informe link HTTPS direto do Hugging Face ou Civitai (.com/.red).")

    if not (name or "").strip():
        raise gr.Error("Informe um nome personalizado ao importar LoRA por URL.")

    url_final, _, _ = resolve_civitai_url_and_token(url_clean, ENGINE.civitai_token, ENGINE.civitai_red_token)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / "adapter.safetensors"
        fetch(url_final, tmp_path, name.strip(), headers={"User-Agent": "Mozilla/5.0"})
        return register(str(tmp_path), name.strip(), model_family, mode)


def library_panel(queue: Dict[str, Any]) -> Tuple[Any, Any, Any]:
    """Painel de cadastro/remoção de LoRAs de vídeo na Aba Biblioteca."""
    with gr.Accordion("🎬 Vídeo · Modelos e LoRAs", open=False):
        gr.Markdown(
            "**Famílias suportadas:** Wan (2.1/2.2), CogVideoX (2B/5B), LTX Video, HunyuanVideo, Krea, MiniMax, FLUX/Qwen/Z-Image.\n"
            "Envie um `.safetensors` local ou cole link direto do Civitai / Hugging Face."
        )
        with gr.Row():
            family = gr.Dropdown(
                choices=[(f.value, f.value) for f in VideoModelFamily],
                label="Família do Modelo",
                value=VideoModelFamily.WAN.value,
            )
            mode = gr.Dropdown(
                choices=["Ambos", "Texto", "Imagem"],
                label="Entrada compatível",
                value="Ambos",
            )
            name = gr.Textbox(
                label="Nome personalizado",
                placeholder="Obrigatório para URL · opcional para arquivo",
            )

        url = gr.Textbox(
            label="Link direto (Civitai ou Hugging Face)",
            placeholder="https://huggingface.co/autor/repo/resolve/main/adapter.safetensors",
        )
        file = gr.File(label="Ou arquivo .safetensors", file_types=[".safetensors"])

        with gr.Row():
            add = gr.Button("💾 Salvar LoRA de vídeo", variant="primary")
            entry = gr.Dropdown(choices=choices(), value=None, label="LoRAs de Vídeo cadastrados", interactive=True)
            remove = gr.Button("🗑️ Remover cadastro")

        status = gr.Markdown()
        saved = add.click(import_video_lora, [file, url, name, family, mode], [entry, status], **queue)
        removed = remove.click(forget, entry, [entry, status], **queue)
        return entry, saved, removed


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
