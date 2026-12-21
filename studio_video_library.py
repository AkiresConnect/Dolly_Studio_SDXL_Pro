"""Biblioteca de LoRAs de vídeo V5.4 — agrupamento, família/modelo alvo, edição completa, pré-download e URL/Arquivo."""
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import gradio as gr
from safetensors import safe_open

from studio_core import ENGINE, normalize_download, resolve_civitai_url_and_token, ui_log, weights_root
from studio_download import fetch
from studio_library import LIBRARY, VIDEO_LORA_GROUP_CHOICES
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
    "MiniMax H3": VideoModelFamily.MINIMAX.value,
    "MiniMax": VideoModelFamily.MINIMAX.value,
    "LTX": VideoModelFamily.LTX.value,
    "LTX Video": VideoModelFamily.LTX.value,
    "LTX Video 2.0": VideoModelFamily.LTX.value,
    "Hunyuan": VideoModelFamily.HUNYUAN.value,
    "HunyuanVideo": VideoModelFamily.HUNYUAN.value,
}

MODE_TO_MODALITIES: Dict[str, Tuple[VideoModality, ...]] = {
    "Texto": (VideoModality.T2V, VideoModality.TI2V),
    "Imagem": (VideoModality.I2V, VideoModality.TI2V),
    "Ambos": (VideoModality.T2V, VideoModality.I2V, VideoModality.TI2V),
}

VIDEO_LORA_FAMILY_CHOICES: List[str] = [
    "Auto (detectar do arquivo)",
    VideoModelFamily.WAN.value,
    VideoModelFamily.MINIMAX.value,
    VideoModelFamily.LTX.value,
    VideoModelFamily.HUNYUAN.value,
]

VIDEO_LORA_SCOPE_CHOICES: List[Tuple[str, str]] = [
    ("Apenas Vídeo", "video"),
    ("Ambos (Vídeo + Imagem)", "both"),
]


def get_video_target_model_choices(family: Optional[str] = None) -> List[str]:
    norm_fam = _normalize_family_name(family) if family and not str(family).startswith("Auto") else None
    items = ["Todos da família"]
    for spec in VIDEO_MODELS.values():
        if norm_fam and spec.family.value != norm_fam:
            continue
        items.append(spec.display_name)
    return items


def _normalize_family_name(model_or_family: Optional[str]) -> Optional[str]:
    if not model_or_family:
        return None
    if str(model_or_family).startswith("Auto"):
        return "Auto"
    spec = get_model_spec(resolve_model_key(model_or_family))
    if spec is not None:
        return spec.family.value
    return FAMILY_ALIASES.get(model_or_family, model_or_family)


def directory() -> Path:
    folder = Path(weights_root()) / "video_loras"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def cached_video_lora(key: str) -> bool:
    row = LIBRARY.video_loras.get(key)
    if not row:
        return False
    sha = row.get("sha", "")
    if sha and (directory() / f"{sha}.safetensors").is_file():
        return True
    src = row.get("source", "")
    return bool(src and not src.startswith("http") and Path(src).is_file())


def choices(
    model: Optional[str] = None,
    mode: Optional[str] = None,
    group: Optional[str] = None,
) -> List[str]:
    """Lista chaves de LoRAs de vídeo compatíveis com o modelo/família, variante, modalidade e grupo."""
    resolved_model_key = resolve_model_key(model) if model else ""
    target_spec = get_model_spec(resolved_model_key) if resolved_model_key else None
    target_family = target_spec.family.value if target_spec else _normalize_family_name(model)
    result: List[str] = []

    for key, row in LIBRARY.video_loras.items():
        row_family = _normalize_family_name(row.get("model"))
        if target_family and target_family != "Auto" and row_family != target_family:
            continue
        if target_spec:
            specific = (row.get("model_target") or "Todos da família").strip()
            if specific and specific != "Todos da família":
                spec_resolved = resolve_model_key(specific)
                if spec_resolved != target_spec.key:
                    continue
        if mode and row.get("mode", "Ambos") not in ("Ambos", mode):
            continue
        if group and group != "Todos" and (row.get("group") or "Geral") != group:
            continue
        result.append(key)
    return result


def get_choices_for_model(
    model_key: str,
    modality: str,
    group: str = "Todos",
) -> List[Tuple[str, str]]:
    """Retorna lista de (rótulo formatado com grupo e modalidade, chave) para Dropdowns de LoRA de vídeo."""
    matched_keys = choices(model_key, modality, group=group)
    out: List[Tuple[str, str]] = []
    for k in matched_keys:
        row = LIBRARY.video_loras[k]
        grp = row.get("group") or "Geral"
        md = row.get("mode") or "Ambos"
        disk_icon = "" if cached_video_lora(k) else " ☁️"
        grp_lbl = f"{grp} · " if grp != "Geral" else ""
        out.append((f"{k} [{grp_lbl}{md}]{disk_icon}", k))
    return out


def get_all_video_lora_groups() -> List[str]:
    base = list(VIDEO_LORA_GROUP_CHOICES)
    for row in LIBRARY.video_loras.values():
        g = (row.get("group") or "").strip()
        if g and g not in base:
            base.append(g)
    return base


def _detect_video_lora_family(keys: List[str], metadata: Dict[str, Any]) -> Optional[str]:
    joined = " ".join(keys).lower()
    base_model = (
        metadata.get("ss_sd_model_name", "")
        or metadata.get("modelspec.base_model", "")
        or metadata.get("ss_base_model_version", "")
    ).lower()
    combined = f"{joined} {base_model} {metadata.get('ss_base_model_version', '')}".lower()

    if any(k in combined for k in ("minimax", "minimax-h3", "h3_video", "audio_proj_in", "token_refiner.", "audio_proj_out", "minimax_h3")):
        return VideoModelFamily.MINIMAX.value
    if "ltx" in combined or "cap_embedder" in joined:
        return VideoModelFamily.LTX.value
    if "hunyuan" in combined or ("double_stream_blocks" in joined and "single_stream_blocks" in joined):
        return VideoModelFamily.HUNYUAN.value
    if any(k in joined for k in ("self_attn.q.", "cross_attn.k.", "attn2.to_k.", "lora_unet_blocks_0_self_attn")) or "wan" in combined:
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
    return triggers[:12]


def _build_download_headers(url: str) -> Dict[str, str]:
    headers = {"User-Agent": "Mozilla/5.0"}
    host = (urlparse(url).hostname or "").lower()
    if host == "huggingface.co":
        hf_tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
        if hf_tok:
            headers["Authorization"] = f"Bearer {hf_tok}"
    return headers


def _validate_remote_url(url_raw: str) -> str:
    url_clean = normalize_download((url_raw or "").strip())
    parsed = urlparse(url_clean)
    if parsed.scheme != "https" or parsed.hostname not in (
        "huggingface.co",
        "civitai.com",
        "civitai.red",
        "www.civitai.com",
        "www.civitai.red",
    ):
        raise gr.Error("Informe link HTTPS direto do Hugging Face ou Civitai (.com/.red).")
    return url_clean


def register(
    file_path: Any,
    name: str,
    model_family: str,
    mode: str,
    model_target: str = "Todos da família",
    group: str = "Geral",
    trigger_words: str = "",
    default_weight: float = 0.75,
    source: str = "",
    scope: str = "video",
    notes: str = "",
) -> Tuple[Any, str]:
    """Valida arquivo .safetensors e registra LoRA de vídeo com agrupamento, família e modelo alvo."""
    fpath = file_path.name if hasattr(file_path, "name") else (str(file_path) if file_path else "")
    norm_family = _normalize_family_name(model_family)
    valid_families = {f.value for f in VideoModelFamily}

    if not fpath or mode not in ("Texto", "Imagem", "Ambos"):
        raise gr.Error("Envie um arquivo .safetensors válido e indique a modalidade.")

    path = Path(fpath)
    clean_name = (name or path.stem).strip()
    if not clean_name:
        raise gr.Error("Nome inválido para o LoRA de vídeo.")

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
    if norm_family == "Auto" or not norm_family:
        norm_family = detected_family or VideoModelFamily.WAN.value
    elif norm_family not in valid_families:
        raise gr.Error(f"Família '{model_family}' inválida. Escolha entre {', '.join(valid_families)}.")
    elif detected_family and detected_family != norm_family:
        ui_log(
            f"[LoRA Vídeo] Família detectada ({detected_family}) difere da selecionada ({norm_family}). Mantida seleção do usuário.",
            "WARNING",
        )

    model_fam = VideoModelFamily(norm_family)
    if mode != "Ambos":
        wanted_mods = MODE_TO_MODALITIES[mode]
        has_modality = any(
            m.family == model_fam and any(mod in m.modalities for mod in wanted_mods)
            for m in VIDEO_MODELS.values()
        )
        if not has_modality:
            raise gr.Error(f"Nenhum modelo da família {norm_family} suporta a modalidade '{mode}'.")

    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()

    dest = directory() / f"{sha}.safetensors"
    if not dest.exists() or dest.stat().st_size != path.stat().st_size:
        part = dest.with_suffix(".part")
        shutil.copyfile(path, part)
        part.replace(dest)

    auto_triggers = ", ".join(_extract_trigger_words(metadata))
    final_triggers = (trigger_words or "").strip() or auto_triggers
    clean_group = (group or "Geral").strip()
    clean_target = (model_target or "Todos da família").strip()
    eff_weight = round(min(max(float(default_weight or 0.75), 0.05), 1.5), 2)

    LIBRARY.video_loras[clean_name] = dict(
        type="both" if scope == "both" else "video",
        model=norm_family,
        model_target=clean_target,
        group=clean_group,
        mode=mode,
        sha=sha,
        source=(source or "").strip(),
        base_hint=metadata.get("ss_sd_model_name", "") or metadata.get("modelspec.base_model", ""),
        trigger_words=final_triggers,
        default_weight=eff_weight,
        notes=(notes or "").strip(),
    )
    LIBRARY.save()
    return (
        gr.update(choices=choices(), value=clean_name),
        f"✅ Salvo em disco · **{clean_name}** · `{norm_family}` · Grupo: `{clean_group}` · `{mode}`",
    )


def download_video_lora_asset(key: str) -> str:
    """Pré-baixa para disco um LoRA de vídeo cadastrado por URL e valida seus tensores/triggers."""
    row = LIBRARY.video_loras.get(key)
    if not row:
        raise ValueError(f"LoRA de vídeo '{key}' não encontrado na biblioteca.")
    sha = row.get("sha", "")
    if sha:
        existing = directory() / f"{sha}.safetensors"
        if existing.is_file() and existing.stat().st_size > 0:
            return f"{existing.stat().st_size / 1e6:.1f} MB em disco"

    src = (row.get("source") or "").strip()
    if not src or not src.startswith("http"):
        raise ValueError(f"LoRA '{key}' não possui URL HTTPS para download.")

    url_clean = _validate_remote_url(src)
    url_final, _, _ = resolve_civitai_url_and_token(url_clean, ENGINE.civitai_token, ENGINE.civitai_red_token)
    headers = _build_download_headers(url_clean)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / "adapter.safetensors"
        fetch(url_final, tmp_path, key, headers=headers)
        with safe_open(str(tmp_path), framework="pt", device="cpu") as tensors:
            keys = list(tensors.keys())
            metadata = tensors.metadata() or {}
        if not any("lora" in k.lower() for k in keys):
            raise ValueError(f"Arquivo baixado para '{key}' não possui camadas LoRA válidas.")
        with tmp_path.open("rb") as f:
            new_sha = hashlib.file_digest(f, "sha256").hexdigest()
        dest = directory() / f"{new_sha}.safetensors"
        if not dest.exists() or dest.stat().st_size != tmp_path.stat().st_size:
            part = dest.with_suffix(".part")
            shutil.copyfile(tmp_path, part)
            part.replace(dest)

    row["sha"] = new_sha
    if not row.get("base_hint"):
        row["base_hint"] = metadata.get("ss_sd_model_name", "") or metadata.get("modelspec.base_model", "")
    if not row.get("trigger_words"):
        row["trigger_words"] = ", ".join(_extract_trigger_words(metadata))
    detected = _detect_video_lora_family(keys, metadata)
    if detected and not row.get("model"):
        row["model"] = detected
    LIBRARY.save()
    return f"{dest.stat().st_size / 1e6:.1f} MB em disco"


def forget(name: str) -> Tuple[Any, str]:
    if name in LIBRARY.video_loras:
        del LIBRARY.video_loras[name]
        LIBRARY.save()
        return gr.update(choices=choices(), value=None), "Cadastro de LoRA de vídeo removido (arquivo em disco preservado)."
    return gr.update(choices=choices(), value=None), "Selecione um LoRA de vídeo cadastrado para remover."


def validate_wan_width(path, model_key):
    if not model_key.startswith("wan22_"):
        return
    expected = 3072 if model_key == "wan22_ti2v_5b" else 5120
    with safe_open(str(path), framework="pt", device="cpu") as tensors:
        for key in tensors.keys():
            if key.endswith(("self_attn.q.lora_down.weight", "attn1.to_q.lora_A.weight")):
                width = tensors.get_slice(key).get_shape()[-1]
                if width in (3072, 5120) and width != expected:
                    raise gr.Error(f"LoRA Wan de {'5B' if width == 3072 else '14B'} incompatível com {model_key}.")
                break


def resolve_loras(
    model_key: str,
    image_mode: bool,
    slots: List[Tuple[Optional[str], float]],
) -> Tuple[Tuple[str, float, str], ...]:
    """Resolve nomes de LoRAs selecionados na UI para tuplas (caminho, peso, nome), baixando sob demanda se necessário."""
    modality = "Imagem" if image_mode else "Texto"
    compatible = set(choices(model_key, modality))
    result: List[Tuple[str, float, str]] = []

    for key, weight in slots:
        if not key or key == "none" or not weight or float(weight) <= 0:
            continue
        if key not in compatible:
            raise gr.Error(f"LoRA '{key}' incompatível com {model_key} ({modality}).")
        row = LIBRARY.video_loras[key]
        sha = row.get("sha", "")
        path = (directory() / f"{sha}.safetensors") if sha else None
        if path is None or not path.is_file():
            if (row.get("source") or "").startswith("http"):
                ui_log(f"[LoRA Vídeo] Baixando pesos de '{key}' sob demanda...")
                download_video_lora_asset(key)
                sha = LIBRARY.video_loras[key]["sha"]
                path = directory() / f"{sha}.safetensors"
            else:
                raise gr.Error(f"Pesos ausentes em disco para '{key}'. Reenvie o arquivo na Biblioteca.")
        with safe_open(str(path), framework="pt", device="cpu") as f:
            detected = _detect_video_lora_family(f.keys(), f.metadata() or {})
        if detected in ("Wan 2.2", "MiniMax H3") and detected != get_model_spec(model_key).family.value:
            raise gr.Error(f"LoRA {key} identificada como {detected}. Confira o modelo selecionado.")
        validate_wan_width(path, model_key)
        result.append((str(path), float(weight), key))

    return tuple(result)


def collect_video_lora_triggers(slots_with_flags: List[Tuple[Optional[str], float, bool]]) -> str:
    """Coleta trigger words sem duplicatas dos LoRAs de vídeo ativos com Triggers=True."""
    seen = set()
    tokens: List[str] = []
    for key, weight, use_trig in slots_with_flags:
        if not key or key == "none" or not use_trig or not weight or float(weight) <= 0:
            continue
        row = LIBRARY.video_loras.get(key)
        if not row:
            continue
        raw = (row.get("trigger_words") or "").strip()
        for part in raw.split(","):
            clean = part.strip()
            if clean and clean.lower() not in seen:
                seen.add(clean.lower())
                tokens.append(clean)
    return ", ".join(tokens)


def get_video_lora_hint(key: Optional[str]) -> Tuple[float, str]:
    """Retorna (peso_padrao, markdown_dica) ao selecionar um LoRA de vídeo."""
    if not key or key == "none" or key not in LIBRARY.video_loras:
        return 0.75, ""
    row = LIBRARY.video_loras[key]
    fam = row.get("model", "Wan 2.2")
    grp = row.get("group", "Geral")
    tgt = row.get("model_target", "Todos da família")
    trig = row.get("trigger_words") or "—"
    w = float(row.get("default_weight", 0.75))
    status = "💾 Em disco" if cached_video_lora(key) else "☁️ URL (baixa ao usar ou na Biblioteca)"
    tgt_txt = f" · `{tgt}`" if tgt and tgt != "Todos da família" else ""
    return w, f"`[{fam} · {grp}]`{tgt_txt} · {status} · Triggers: `{trig}`"


def get_video_lora_edit_fields(key: Optional[str]):
    """Retorna campos preenchidos para o editor de LoRAs de vídeo na Biblioteca."""
    if not key or key not in LIBRARY.video_loras:
        return (
            "",
            "",
            VideoModelFamily.WAN.value,
            "Todos da família",
            "Geral",
            "Ambos",
            "",
            0.75,
            "video",
            "",
        )
    row = LIBRARY.video_loras[key]
    return (
        key,
        row.get("source", ""),
        _normalize_family_name(row.get("model")) or VideoModelFamily.WAN.value,
        row.get("model_target", "Todos da família"),
        row.get("group", "Geral"),
        row.get("mode", "Ambos"),
        row.get("trigger_words", ""),
        float(row.get("default_weight", 0.75)),
        "both" if row.get("type") == "both" else "video",
        row.get("notes", ""),
    )


def import_video_lora(
    file: Any,
    url: str,
    name: str,
    model_family: str,
    mode: str,
    model_target: str = "Todos da família",
    group: str = "Geral",
    trigger_words: str = "",
    default_weight: float = 0.75,
    validate_now: bool = True,
    scope: str = "video",
    notes: str = "",
) -> Tuple[Any, str]:
    """Importa/cadastra LoRA de vídeo por arquivo local .safetensors OU URL direta (Civitai / Hugging Face)."""
    url_clean = (url or "").strip()
    if not url_clean:
        return register(
            file,
            name,
            model_family,
            mode,
            model_target=model_target,
            group=group,
            trigger_words=trigger_words,
            default_weight=default_weight,
            source="",
            scope=scope,
            notes=notes,
        )
    if file is not None:
        raise gr.Error("Use arquivo local OU link direto HTTPS, apenas um por vez.")

    url_clean = _validate_remote_url(url_clean)
    clean_name = (name or "").strip()
    if not clean_name:
        stem = Path(urlparse(url_clean).path).stem
        if stem and stem not in ("models", "download"):
            clean_name = stem
        else:
            raise gr.Error("Informe um nome personalizado ao cadastrar LoRA por URL.")

    norm_family = _normalize_family_name(model_family)
    if not validate_now:
        if norm_family in (None, "Auto"):
            target = get_model_spec(model_target)
            if not target:
                raise gr.Error("Para baixar depois, escolha a família ou o modelo da LoRA.")
            norm_family = target.family.value
        eff_fam = VideoModelFamily.WAN.value if norm_family in (None, "Auto") else norm_family
        if eff_fam not in {f.value for f in VideoModelFamily}:
            eff_fam = VideoModelFamily.WAN.value
        clean_group = (group or "Geral").strip()
        LIBRARY.video_loras[clean_name] = dict(
            type="both" if scope == "both" else "video",
            model=eff_fam,
            model_target=(model_target or "Todos da família").strip(),
            group=clean_group,
            mode=mode if mode in ("Texto", "Imagem", "Ambos") else "Ambos",
            sha="",
            source=url_clean,
            base_hint="",
            trigger_words=(trigger_words or "").strip(),
            default_weight=round(min(max(float(default_weight or 0.75), 0.05), 1.5), 2),
            notes=(notes or "").strip(),
        )
        LIBRARY.save()
        return (
            gr.update(choices=choices(), value=clean_name),
            f"☁️ Catalogado por URL · **{clean_name}** · `{eff_fam}` · Grupo: `{clean_group}` (disponível na Central de Pré-Download).",
        )

    url_final, _, _ = resolve_civitai_url_and_token(url_clean, ENGINE.civitai_token, ENGINE.civitai_red_token)
    headers = _build_download_headers(url_clean)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / "adapter.safetensors"
        fetch(url_final, tmp_path, clean_name, headers=headers)
        return register(
            str(tmp_path),
            clean_name,
            model_family,
            mode,
            model_target=model_target,
            group=group,
            trigger_words=trigger_words,
            default_weight=default_weight,
            source=url_clean,
            scope=scope,
            notes=notes,
        )


__all__ = [
    "VIDEO_LORA_FAMILY_CHOICES",
    "VIDEO_LORA_SCOPE_CHOICES",
    "get_video_target_model_choices",
    "get_all_video_lora_groups",
    "directory",
    "cached_video_lora",
    "download_video_lora_asset",
    "choices",
    "get_choices_for_model",
    "get_video_lora_hint",
    "get_video_lora_edit_fields",
    "collect_video_lora_triggers",
    "register",
    "forget",
    "resolve_loras",
    "import_video_lora",
    "_detect_video_lora_family",
    "_extract_trigger_words",
]
