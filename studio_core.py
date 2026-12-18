# studio_core.py — Core do Dolly Studio 5.1
# Encoding: UTF-8
from collections import deque
import gc
import hashlib
import logging
import math
import os
import re
import shutil
import subprocess
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, parse_qsl, urlencode, urlparse

import cv2
import numpy as np
import torch
from PIL import Image, ImageFilter
from diffusers import (
    AutoencoderKL,
    AutoPipelineForImage2Image,
    AutoPipelineForInpainting,
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
    EulerDiscreteScheduler,
    StableDiffusionXLPipeline,
)
from safetensors import safe_open
from transformers import (
    CLIPImageProcessor,
    CLIPTextModel,
    CLIPTextModelWithProjection,
    CLIPVisionModelWithProjection,
)

# Diretórios e constantes
ROOT_DIR = os.environ.get("DOLLY_ROOT", "/content")
DEFAULT_OUTPUT_DIR = os.path.join(ROOT_DIR, "studio_outputs")
DRIVE_OUTPUT_DIR = os.path.join(ROOT_DIR, "drive/MyDrive/StudioSDXL_Outputs")
CACHE_DIR = os.path.join(ROOT_DIR, "studio_cache")
LORA_CACHE_DIR = os.path.join(CACHE_DIR, "loras")
VIDEO_LORA_CACHE_DIR = os.path.join(CACHE_DIR, "video_loras")
SDXL_BASE_REPO = "stabilityai/stable-diffusion-xl-base-1.0"
VAE_FP16_FIX_REPO = "madebyollin/sdxl-vae-fp16-fix"
MAX_PROMPT_CHUNKS = 8

for d in (DEFAULT_OUTPUT_DIR, CACHE_DIR, LORA_CACHE_DIR, VIDEO_LORA_CACHE_DIR):
    os.makedirs(d, exist_ok=True)

LOG_PATH = os.path.join(DEFAULT_OUTPUT_DIR, "studio.log")
UI_LOG_BUFFER: deque = deque(maxlen=200)
_UI_LOG_LOCK = threading.Lock()


class _MemoryLogHandler(logging.Handler):
    _studio_mem_handler = True

    def emit(self, record):
        try:
            ts = time.strftime("%H:%M:%S", time.localtime(record.created))
            line = f"[{ts}] [{record.levelname}] {record.getMessage()}"
            with _UI_LOG_LOCK:
                UI_LOG_BUFFER.append(line)
        except Exception:
            pass


logging.basicConfig(
    filename=LOG_PATH,
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("studio_sdxl")
logger.setLevel(logging.INFO)
logger.handlers = [h for h in logger.handlers if not getattr(h, "_studio_mem_handler", False)]
logger.addHandler(_MemoryLogHandler())


def ui_log(message: str, level: str = "INFO"):
    lvl = getattr(logging, level.upper(), logging.INFO)
    logger.log(lvl, message)


def get_recent_logs(max_lines: int = 50) -> str:
    with _UI_LOG_LOCK:
        lines = list(UI_LOG_BUFFER)[-max_lines:]
    return "\n".join(lines) if lines else "Aguardando eventos..."


def clear_ui_logs() -> str:
    with _UI_LOG_LOCK:
        UI_LOG_BUFFER.clear()
    ui_log("Log em tempo real limpo.")
    return get_recent_logs()


# Job control
_jobs: Dict[str, threading.Event] = {}
_job_lock = threading.Lock()


def start_job(session: Optional[str]) -> threading.Event:
    with _job_lock:
        cancel = threading.Event()
        _jobs[session] = cancel
        return cancel


def stop_job(session: Optional[str]) -> bool:
    with _job_lock:
        cancel = _jobs.get(session)
        if cancel is None:
            return False
        cancel.set()
        return True


def finish_job(session: Optional[str], cancel: threading.Event):
    with _job_lock:
        if _jobs.get(session) is cancel:
            del _jobs[session]


PERSIST_WEIGHTS = os.getenv("DOLLY_PESOS_DRIVE") == "1"
PERSIST_VIDEO = os.getenv("DOLLY_VIDEO_DRIVE") == "1"
_TRANSLATION_CACHE: Dict[str, str] = {}

RESOLUTIONS = {
    "sq_1024": (1024, 1024), "port_896": (896, 1152), "feed_896": (896, 1088),
    "story_768": (768, 1344), "land_1152": (1152, 896), "dslr_1216": (1216, 832),
    "cine_1344": (1344, 768), "custom": (1024, 1024),
}
RESOLUTION_CHOICES = [
    ("Quadrado 1024²", "sq_1024"), ("Retrato 3:4 (896x1152)", "port_896"),
    ("Feed Vertical 4:5 (896x1088)", "feed_896"), ("Stories 9:16 (768x1344)", "story_768"),
    ("Paisagem 4:3 (1152x896)", "land_1152"), ("Camera DSLR 3:2 (1216x832)", "dslr_1216"),
    ("Cinema 16:9 (1344x768)", "cine_1344"), ("Personalizado", "custom"),
]

SAMPLER_CHOICES = [
    ("DPM++ 2M Karras (Padrao)", "dpmpp_2m_karras"),
    ("DPM++ 2M SDE Karras (Textura/Foto)", "dpmpp_sde_karras"),
    ("Euler a (Criativo/Ilustracao)", "euler_a"),
    ("Euler Trailing (Lightning)", "euler_trailing"),
]

ACCEL_CHOICES = [
    ("Desativado (Qualidade maxima)", "none"),
    ("SDXL-Lightning 4 Passos (Turbo)", "lightning_4"),
    ("SDXL-Lightning 8 Passos (Rapido)", "lightning_8"),
]

QUALITY_PROFILE_CHOICES = [
    ("Turbo 4p (Rascunho)", "turbo_4"), ("Rapido 8p (Teste)", "fast_8"),
    ("Previa 16 passos", "preview"), ("Padrao (28p)", "balanced"),
    ("Alta + Face Fix (38p)", "quality"), ("Manual", "manual"),
]

ANATOMY_NEGATIVE_BOOST = (
    "deformed iris, deformed pupils, cross-eyed, asymmetric face, mutated hands, "
    "fused fingers, too many fingers, extra fingers, missing fingers, malformed limbs, "
    "extra arms, extra legs, disfigured body, bad proportions, plastic skin, uncanny valley"
)


def check_cuda() -> Tuple[str, float, torch.dtype]:
    if os.getenv("DOLLY_CPU_TEST") == "1":
        return "CPU de teste", 0, torch.float32
    if not torch.cuda.is_available():
        raise RuntimeError(
            "GPU CUDA nao detectada. Va em 'Tempo de execucao -> Alterar tipo de tempo de execucao', "
            "selecione GPU T4/L4/A100 e execute novamente."
        )
    name = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    major, _ = torch.cuda.get_device_capability(0)
    if major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        dtype = torch.bfloat16
    else:
        dtype = torch.float16
    return name, vram, dtype


# Traducao PT->EN
_GOOGLE_TR_COOLDOWN_UNTIL: float = 0.0
_PT_DIACRITIC_RE = re.compile(r"[áàâãéêíóôõúçÁÀÂÃÉÊÍÓÔÕÚÇ]")
_PT_WORD_RE = re.compile(
    r"\b("
    r"com|sem|para|pelo|pela|pelos|pelas|uma|uns|umas|dos|das|nos|nas|num|numa|na|ao|aos|"
    r"seu|sua|seus|suas|este|esta|essa|essa|aquele|aquela|entre|sobre|perto|longe|onde|como|muito|pouco|"
    r"mulher|homem|jovem|menina|menino|garota|garoto|crianca|idoso|idosa|pessoa|pessoas|personagem|"
    r"cabelo|cabelos|olho|olhos|rosto|pele|boca|labiose|sorriso|sorrindo|olhando|"
    r"sentada|sentado|andando|correndo|segurando|vestindo|usando|encostada|encostado|deitada|deitado|"
    r"praia|rua|cidade|noite|dia|tarde|manha|chuva|vento|luz|luzes|sombra|sombras|fundo|"
    r"gato|gata|gatos|cachorro|cachorros|dormindo|jardim|carro|moto|casa|quarto|sala|janela|porta|floresta|arvore|arvores|mar|agua|ceu|nuvens|asfalto|"
    r"camisa|camiseta|jaqueta|casaco|vestido|calca|saia|biquini|oculos|chapeu|sapato|tenis|roupa|roupas|"
    r"braco|bracos|mao|maos|perna|pernas|corpo|cruzados|cruzadas|"
    r"vermelho|vermelha|azul|verde|amarelo|amarela|preto|preta|branco|branca|cinza|roxo|roxa|prata|dourado|dourada|"
    r"escuro|escura|claro|clara|longo|longa|curto|curta|grande|pequeno|pequena|molhado|molhada|"
    r"cena|cenario|ambiente|foto|fotografia|retrato|desenho|estilo|lente|iluminacao|angulo|foco|desfocado|"
    r"realista|bonito|bonita|lindo|linda|feliz|triste|serio|seria|bravo|brava|urbano|urbana"
    r")\b", re.IGNORECASE,
)


def _looks_portuguese(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    if _PT_DIACRITIC_RE.search(t):
        return True
    return bool(_PT_WORD_RE.search(t))


def _translate_via_providers(items: List[str]) -> Tuple[List[str], str]:
    global _GOOGLE_TR_COOLDOWN_UNTIL
    if time.time() < _GOOGLE_TR_COOLDOWN_UNTIL:
        raise RuntimeError("Tradutor em pausa apos falha de rede")
    try:
        import requests
        response = requests.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": "pt", "tl": "en", "dt": "t", "q": "\n|||\n".join(items)},
            timeout=(3, 5),
        )
        response.raise_for_status()
        translated = "".join(row[0] for row in response.json()[0] if row and row[0])
        parts = [t.strip() for t in re.split(r"\s*\|\|\|\s*", translated)]
        if len(parts) == len(items) and all(parts):
            return parts, "Google"
    except Exception:
        _GOOGLE_TR_COOLDOWN_UNTIL = time.time() + 30
    if len(items) == 1 and len(items[0].encode()) <= 500:
        try:
            import requests
            r = requests.get("https://api.mymemory.translated.net/get",
                             params={"q": items[0], "langpair": "pt|en"}, timeout=(2, 3))
            data = r.json()
            if data.get("responseStatus") == 200 and not data.get("quotaFinished"):
                return [data["responseData"]["translatedText"]], "MyMemory"
        except Exception:
            pass
    raise RuntimeError("Sem resposta valida do tradutor")


def translate_batch_pt_en(texts: List[str], force=False) -> List[str]:
    results = [(t or "").strip() for t in texts]
    pending_indices, pending_texts = [], []
    for idx, clean in enumerate(results):
        if not clean:
            continue
        if clean in _TRANSLATION_CACHE:
            results[idx] = _TRANSLATION_CACHE[clean]
            continue
        if not force and not _looks_portuguese(clean):
            continue
        pending_indices.append(idx)
        pending_texts.append(clean)
    if not pending_texts:
        return results
    try:
        translated_list, provider = _translate_via_providers(pending_texts)
        for idx, orig, tr in zip(pending_indices, pending_texts, translated_list):
            final_tr = (tr or orig).strip()
            _TRANSLATION_CACHE[orig] = final_tr
            results[idx] = final_tr
        ui_log(f"Tradutor PT->EN ({provider}): {len([t for t in translated_list if t.lower()!=orig.lower()])} bloco(s)")
        return results
    except Exception as exc:
        ui_log(f"Tradutor indisponivel: {exc}", "WARNING")
        return results


def translate_text_pt_en(text: str) -> str:
    return translate_batch_pt_en([text])[0]


# Utilitarios de arquivo/download
def _build_safe_cache_filename(url: str, default_ext: str = ".safetensors") -> str:
    parsed = urlparse(url)
    params = sorted((k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True)
                    if k.lower() not in {"token", "api_key", "access_token"})
    origin = parsed._replace(query=urlencode(params), fragment="").geturl()
    key = hashlib.sha256(origin.encode()).hexdigest()[:24]
    stem = os.path.basename(parsed.path.rstrip("/")).removesuffix(default_ext)
    return f"{re.sub(r'[^a-zA-Z0-9._-]', '_', stem)[:70]}_{key}{default_ext}"


def resolve_civitai_url_and_token(
    url: str, civitai_token: str = "", civitai_red_token: str = ""
) -> Tuple[str, str, str]:
    url_clean = url.strip()
    parsed = urlparse(url_clean)
    host = parsed.hostname if parsed.scheme == "https" else ""
    tok_com = (civitai_token or os.environ.get("CIVITAI_TOKEN", "")).strip()
    tok_red = (civitai_red_token or os.environ.get("CIVITAI_RED_TOKEN", "")).strip()
    if host in {"civitai.red", "www.civitai.red"}:
        chosen = tok_red or tok_com
        if "token=" not in url_clean and chosen:
            url_clean += ("&" if "?" in url_clean else "?") + f"token={chosen}"
        return url_clean, chosen, "CIVITAI_RED_TOKEN"
    if host in {"civitai.com", "www.civitai.com"}:
        chosen = tok_com
        if "token=" not in url_clean and chosen:
            url_clean += ("&" if "?" in url_clean else "?") + f"token={chosen}"
        return url_clean, chosen, "CIVITAI_TOKEN"
    return url_clean, "", ""


def weights_root() -> str:
    return os.path.join(DRIVE_OUTPUT_DIR, "pesos") if PERSIST_WEIGHTS else CACHE_DIR


def video_weights_root() -> str:
    return os.path.join(DRIVE_OUTPUT_DIR, "pesos/video") if PERSIST_WEIGHTS else VIDEO_LORA_CACHE_DIR


def normalize_download(url: str) -> str:
    return url.replace("/blob/", "/resolve/", 1) if urlparse(url).hostname == "huggingface.co" else url


def checkpoint_target(source: str) -> Path:
    if source.startswith("http"):
        directory = Path(weights_root()) / "checkpoints" if PERSIST_WEIGHTS else Path(CACHE_DIR)
        return directory / _build_safe_cache_filename(normalize_download(source))
    if os.path.isdir(source) or source.endswith(".safetensors") or os.path.isabs(source):
        return Path(source)
    from studio_download import repo_folder
    return repo_folder(source, weights_root())


def cached_checkpoint(source: str) -> bool:
    target = checkpoint_target(source)
    if target.is_file():
        return target.stat().st_size > 0
    if target.is_dir():
        return (target / "model_index.json").is_file()
    return False


# Inspecao de arquivos safetensors (SDXL + Video)
def _extract_top_tags_from_metadata(meta: Dict[str, str], limit: int = 8) -> List[str]:
    tags = []
    for key in ("modelspec.trigger_words", "ss_trigger_words", "trigger_words"):
        raw = meta.get(key)
        if raw:
            for item in str(raw).split(","):
                t = item.strip()
                if t and t not in tags:
                    tags.append(t)
    return tags[:limit]


def infer_sdxl_family(base_model_hint: str, trigger_words: Optional[List[str]] = None, filename: str = "") -> str:
    combined = f"{base_model_hint or ''} {filename or ''}".lower()
    tags_low = " ".join(trigger_words or []).lower()
    if any(k in combined for k in ("pony", "autismmix", "pdxl", "tponynai")) or "score_9" in tags_low:
        return "Pony"
    if any(k in combined for k in ("noobai", "noob_ai", "noob-xl", "noobxl", "vpred_noob")):
        return "NoobAI"
    if any(k in combined for k in ("illustrious", "ilxl", "wai-nsfw", "wai_nsfw", "hassaku_xl_illustrious", "rouwei")):
        return "Illustrious"
    if any(k in combined for k in ("sd_xl_base", "sdxl", "juggernaut", "realvis", "animagine",
                                     "dreamshaperxl", "protovision", "copax", "stable-diffusion-xl")):
        return "SDXL 1.0"
    return "Nao identificada"


def infer_video_family(keys: List[str], metadata: Dict) -> str:
    joined = " ".join(keys).lower()
    base_model = metadata.get("ss_sd_model_name", "") or metadata.get("modelspec.base_model", "")
    if any(k in joined for k in ("transformer_blocks", "patch_embed", "time_embed")) and "wan" in (joined + base_model).lower():
        return "Wan 2.2"
    if any(k in joined for k in ("cogvideo", "cog_video")):
        return "CogVideoX"
    if any(k in joined for k in ("ltx", "cap_embedder")):
        return "LTX Video"
    if any(k in joined for k in ("double_stream_blocks", "single_stream_blocks")):
        return "HunyuanVideo"
    if any(k in joined for k in ("krea", "krea_video")):
        return "Krea"
    if any(k in joined for k in ("minimax", "h3_video")):
        return "MiniMax"
    if any(k in joined for k in ("flux", "double_blocks", "single_blocks")):
        return "FLUX"
    if any(k in joined for k in ("qwen", "qwen_image")):
        return "Qwen Image"
    if any(k in joined for k in ("zimage", "z_image")):
        return "Z-Image"
    return "Nao identificada"


def inspect_safetensors_file(file_path: str) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "path": file_path, "size_mb": round(os.path.getsize(file_path) / (1024 * 1024), 1),
        "kind": "unknown", "compatible_sdxl": False, "family": "Nao identificada",
        "has_clip_l": False, "has_clip_g": False, "has_vae": False,
        "base_model_hint": "", "trigger_words": [], "summary": "",
        "is_video_model": False, "video_family": "", "video_modalities": [],
    }
    try:
        with safe_open(file_path, framework="pt", device="cpu") as f:
            keys = list(f.keys())
            meta = f.metadata() or {}
    except Exception as exc:
        info["kind"] = "corrupted"
        info["summary"] = f"Arquivo .safetensors invalido: {exc}"
        return info

    info["base_model_hint"] = meta.get("ss_sd_model_name") or meta.get("ss_base_model_version") or meta.get("modelspec.architecture") or ""
    info["trigger_words"] = _extract_top_tags_from_metadata(meta)
    info["family"] = infer_sdxl_family(info["base_model_hint"], info["trigger_words"], os.path.basename(file_path))
    info["video_family"] = infer_video_family(keys, meta)
    info["is_video_model"] = info["video_family"] != "Nao identificada"

    is_flux_or_dit = any(
        k.startswith(("double_blocks.", "single_blocks.", "lora_transformer_", "transformer.single_transformer_blocks"))
        or ".double_blocks." in k or "joint_blocks." in k or "cap_embedder." in k
        for k in keys
    )
    if is_flux_or_dit:
        info["kind"] = "incompatible_dit"
        info["compatible_sdxl"] = False
        info["summary"] = "Arquitetura FLUX/SD3/DiT detectada. Suportado: SDXL/Illustrious/NoobAI/Pony + Modelos de Video."
        return info

    is_lycoris = any((".hada_w" in k or ".lokr_w" in k or ".dora_scale" in k) for k in keys)
    is_lora = any(
        ("lora_down" in k or "lora_up" in k or "lora_A" in k or "lora_B" in k or
         k.startswith(("lora_unet_", "lora_te1_", "lora_te2_", "lora_te_")))
        for k in keys
    )
    has_base_unet = any(
        k.startswith(("model.diffusion_model.input_blocks.", "unet.down_blocks.")) and "lora" not in k
        for k in keys
    )

    if (is_lora or is_lycoris) and not has_base_unet:
        is_sdxl_lora = any(
            ("lora_te2_" in k or "text_encoder_2" in k or "label_emb" in k or "add_embedding" in k or
             "input_blocks_4_1_transformer_blocks_1" in k or "down_blocks_1_attentions_0_transformer_blocks_1" in k)
            for k in keys
        )
        if any(tag in info["base_model_hint"].lower() for tag in ("sdxl", "xl", "illustrious", "noob", "pony")):
            is_sdxl_lora = True

        if is_lycoris:
            info["kind"] = "lora_lycoris"
            info["compatible_sdxl"] = False
            info["summary"] = "LyCORIS (LoHa/LoKr/DoRA) detectado. Suportamos apenas LoRA padrao."
            return info
        if is_sdxl_lora:
            info["kind"] = "lora_sdxl"
            info["compatible_sdxl"] = True
            info["summary"] = f"LoRA SDXL valido ({info['size_mb']} MB | Familia: {info['family']})."
        else:
            info["kind"] = "lora_sd15"
            info["compatible_sdxl"] = False
            info["summary"] = "LoRA SD 1.5 detectado (incompativel com SDXL)."
        return info

    if has_base_unet:
        has_sdxl_marker = any(
            ("conditioner.embedders.1" in k or "model.diffusion_model.label_emb" in k or
             "text_encoder_2" in k or "unet.add_embedding" in k)
            for k in keys
        )
        if not has_sdxl_marker:
            info["kind"] = "checkpoint_sd15"
            info["compatible_sdxl"] = False
            info["summary"] = "Checkpoint SD 1.5 detectado."
            return info
        has_clip_l = any(k.startswith(("conditioner.embedders.0.", "text_encoder.")) for k in keys)
        has_clip_g = any(k.startswith(("conditioner.embedders.1.", "text_encoder_2.")) for k in keys)
        has_vae = any(k.startswith(("first_stage_model.", "vae.")) for k in keys)
        info["has_clip_l"] = has_clip_l
        info["has_clip_g"] = has_clip_g
        info["has_vae"] = has_vae
        info["compatible_sdxl"] = True
        if has_clip_l and has_clip_g:
            info["kind"] = "checkpoint_sdxl"
            info["summary"] = f"Checkpoint SDXL completo ({info['size_mb']} MB)."
        else:
            info["kind"] = "checkpoint_sdxl_no_clip"
            info["summary"] = f"Checkpoint SDXL sem CLIP ({info['size_mb']} MB) — encoders injetados automaticamente."
        return info

    if info["is_video_model"]:
        info["kind"] = "video_checkpoint"
        info["compatible_sdxl"] = False
        info["summary"] = f"Checkpoint de video detectado: {info['video_family']}."
        return info

    info["summary"] = f"Formato nao reconhecido ({info['size_mb']} MB)."
    return info


# Base Engine
class BaseEngine:
    def __init__(self):
        self.gpu_name, self.vram_gb, self.dtype = check_cuda()
        self.peer = None

    def claim_gpu(self):
        if self.peer is not None and self.peer.loaded():
            self.peer.unload_all()

    def loaded(self) -> bool:
        return hasattr(self, "pipe") and self.pipe is not None


# Studio Engine (SDXL)
class StudioEngine(BaseEngine):
    def __init__(self):
        super().__init__()
        self.device = "cpu" if self.dtype == torch.float32 else "cuda"
        self.recommended_offload = 0 < self.vram_gb <= 16.5
        self.pipe: Optional[StableDiffusionXLPipeline] = None
        self.model_id: Optional[str] = None
        self.use_offload: bool = self.recommended_offload
        self.use_vae_fp16_fix: bool = False
        self.fp16_fix_vae = None
        self.active_sampler: Optional[str] = None
        self.active_lora_signature: Optional[tuple] = None
        self.active_peft_layers: int = 0
        self.active_adapters_desc: str = "Nenhum"
        self.ip_adapter_mode: Optional[str] = None
        self.image_encoder = None
        self.feature_extractor = None
        self.output_dir = DEFAULT_OUTPUT_DIR
        self.use_drive = False
        self.civitai_token: str = os.environ.get("CIVITAI_TOKEN", "").strip()
        self.civitai_red_token: str = os.environ.get("CIVITAI_RED_TOKEN", "").strip()
        ui_log(f"StudioEngine: {self.gpu_name} ({self.vram_gb:.1f}GB) | {self.dtype} | Offload: {self.recommended_offload}")

    def set_civitai_token(self, token: str) -> str:
        clean = (token or "").strip()
        self.civitai_token = clean
        if clean:
            os.environ["CIVITAI_TOKEN"] = clean
            masked = f"...{clean[-4:]}" if len(clean) >= 4 else "***"
            msg = f"Token Civitai (.com) aplicado ({masked})."
        else:
            os.environ.pop("CIVITAI_TOKEN", None)
            msg = "Token Civitai (.com) removido."
        ui_log(msg)
        return msg

    def set_civitai_red_token(self, token: str) -> str:
        clean = (token or "").strip()
        self.civitai_red_token = clean
        if clean:
            os.environ["CIVITAI_RED_TOKEN"] = clean
            masked = f"...{clean[-4:]}" if len(clean) >= 4 else "***"
            msg = f"Token Civitai (.red) aplicado ({masked})."
        else:
            os.environ.pop("CIVITAI_RED_TOKEN", None)
            msg = "Token Civitai (.red) removido."
        ui_log(msg)
        return msg

    def _mask_token(self, tok: str) -> str:
        if not tok:
            return "Nao configurado"
        return f"OK (***{tok[-4:]})" if len(tok) >= 4 else "OK"

    def get_status_text(self) -> str:
        alloc = torch.cuda.memory_allocated(0) / (1024 ** 3) if torch.cuda.is_available() else 0
        res = torch.cuda.memory_reserved(0) / (1024 ** 3) if torch.cuda.is_available() else 0
        tok_com = self.civitai_token or os.environ.get("CIVITAI_TOKEN", "").strip()
        tok_red = self.civitai_red_token or os.environ.get("CIVITAI_RED_TOKEN", "").strip()
        if self.device == "cpu":
            vae_mode = "CPU de teste"
        elif self.dtype == torch.float16:
            vae_mode = "FP16-Fix (T4 rapido)" if self.use_vae_fp16_fix else "Nativo + upcast auto (T4)"
        else:
            vae_mode = "bfloat16 nativo (L4/A100)"
        return (
            f"GPU: {self.gpu_name} | Precisao: {str(self.dtype).replace('torch.', '')} | VAE: {vae_mode}\n"
            f"VRAM: {alloc:.2f} GB alocada / {res:.2f} GB reservada (Total: {self.vram_gb:.1f} GB)\n"
            f"Modelo ativo: {self.model_id or 'Nenhum (carrega sob demanda)'} | CPU Offload: {self.use_offload}\n"
            f"Adaptadores/LoRA: {self.active_adapters_desc} (Camadas PEFT: {self.active_peft_layers})\n"
            f"IP-Adapter: {self.ip_adapter_mode or 'Descarregado'}\n"
            f"Civitai .com: {self._mask_token(tok_com)} | Civitai .red: {self._mask_token(tok_red)}\n"
            f"Pasta de saida: {self.output_dir}"
        )

    def set_drive_mode(self, enable: bool) -> str:
        if enable:
            if not os.path.exists("/content/drive/MyDrive"):
                return "Google Drive nao montado. Marque MONTAR_GOOGLE_DRIVE no Launcher."
            os.makedirs(DRIVE_OUTPUT_DIR, exist_ok=True)
            self.output_dir = DRIVE_OUTPUT_DIR
            self.use_drive = True
            msg = f"Salvamento automatico no Google Drive ATIVADO: {self.output_dir}"
        else:
            self.output_dir = DEFAULT_OUTPUT_DIR
            self.use_drive = False
            msg = f"Salvamento local restaurado: {self.output_dir}"
        ui_log(msg)
        return msg

    def _apply_vae_optimizations(self, pipe, use_vae_fp16_fix: bool = False):
        if not hasattr(pipe, "vae") or pipe.vae is None:
            return
        if self.dtype == torch.float16:
            if use_vae_fp16_fix:
                try:
                    if self.fp16_fix_vae is None:
                        ui_log("Carregando VAE FP16-Fix (madebyollin/sdxl-vae-fp16-fix) para T4...")
                        self.fp16_fix_vae = AutoencoderKL.from_pretrained(
                            VAE_FP16_FIX_REPO, torch_dtype=torch.float16
                        )
                    pipe.vae = self.fp16_fix_vae
                    if hasattr(pipe.vae, "config"):
                        pipe.vae.config.force_upcast = False
                except Exception as exc:
                    ui_log(f"Falha ao carregar VAE FP16-Fix: {exc}", "WARNING")
                    pipe.vae.to(dtype=torch.float16)
                    if hasattr(pipe.vae, "config"):
                        pipe.vae.config.force_upcast = True
            else:
                pipe.vae.to(dtype=torch.float16)
                if hasattr(pipe.vae, "config"):
                    pipe.vae.config.force_upcast = True
        if hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()
        if hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()

    def unload_all(self) -> str:
        for attr in ["pipe", "image_encoder", "fp16_fix_vae"]:
            obj = getattr(self, attr, None)
            if obj is not None:
                del obj
                setattr(self, attr, None)
        self.model_id = None
        self.active_lora_signature = None
        self.active_peft_layers = 0
        self.active_adapters_desc = "Nenhum"
        self.active_sampler = None
        self.ip_adapter_mode = None
        gc.collect()
        torch.cuda.empty_cache()
        ui_log("StudioEngine: VRAM limpa.")
        return "Modelos descarregados e VRAM limpa."

    def _load_single_file_with_fallback(self, ckpt_path: str) -> StableDiffusionXLPipeline:
        meta_info = inspect_safetensors_file(ckpt_path)
        kind = meta_info["kind"]
        if kind in ("lora_sdxl", "lora_sd15", "lora_lycoris"):
            raise ValueError(
                f"Este arquivo e um LoRA ({meta_info['size_mb']} MB), nao um Checkpoint Base! "
                "Cadastre na secao de LoRAs da Aba 5 (Biblioteca)."
            )
        if not meta_info["compatible_sdxl"] and kind not in ("unknown",):
            raise ValueError(meta_info["summary"])

        extra_kwargs: Dict[str, Any] = {}
        if not meta_info["has_clip_l"]:
            ui_log("Checkpoint sem CLIP-L embutido — injetando text_encoder padrao SDXL 1.0.")
            extra_kwargs["text_encoder"] = CLIPTextModel.from_pretrained(
                SDXL_BASE_REPO, subfolder="text_encoder", torch_dtype=self.dtype
            )
        if not meta_info["has_clip_g"]:
            ui_log("Checkpoint sem CLIP-G embutido — injetando text_encoder_2 padrao SDXL 1.0.")
            extra_kwargs["text_encoder_2"] = CLIPTextModelWithProjection.from_pretrained(
                SDXL_BASE_REPO, subfolder="text_encoder_2", torch_dtype=self.dtype
            )
        if kind in ("checkpoint_sdxl", "checkpoint_sdxl_no_clip") and not meta_info["has_vae"]:
            ui_log("Checkpoint sem VAE embutido — injetando VAE padrao SDXL 1.0.")
            extra_kwargs["vae"] = AutoencoderKL.from_pretrained(
                SDXL_BASE_REPO, subfolder="vae", torch_dtype=self.dtype
            )

        try:
            return StableDiffusionXLPipeline.from_single_file(
                ckpt_path, torch_dtype=self.dtype, use_safetensors=True, **extra_kwargs
            )
        except Exception as exc:
            err_name = type(exc).__name__
            if "SingleFileComponentError" in err_name or "CLIPTextModel" in str(exc):
                ui_log(f"Retry com fallback explicito de CLIP/VAE: {exc}", "WARNING")
                te1 = extra_kwargs.get("text_encoder") or CLIPTextModel.from_pretrained(
                    SDXL_BASE_REPO, subfolder="text_encoder", torch_dtype=self.dtype
                )
                te2 = extra_kwargs.get("text_encoder_2") or CLIPTextModelWithProjection.from_pretrained(
                    SDXL_BASE_REPO, subfolder="text_encoder_2", torch_dtype=self.dtype
                )
                vae = extra_kwargs.get("vae") or AutoencoderKL.from_pretrained(
                    SDXL_BASE_REPO, subfolder="vae", torch_dtype=self.dtype
                )
                return StableDiffusionXLPipeline.from_single_file(
                    ckpt_path, torch_dtype=self.dtype, use_safetensors=True,
                    text_encoder=te1, text_encoder_2=te2, vae=vae
                )
            raise

    def ensure_base_model(
        self, model_id: str, use_offload: bool, use_vae_fp16_fix: bool = False
    ) -> StableDiffusionXLPipeline:
        self.claim_gpu()
        eff_fp16_vae = bool(use_vae_fp16_fix) and (self.dtype == torch.float16)
        if (
            self.pipe is not None
            and self.model_id == model_id
            and self.use_offload == use_offload
            and self.use_vae_fp16_fix == eff_fp16_vae
        ):
            return self.pipe

        from studio_download import DOWNLOADS
        if DOWNLOADS.busy(model_id):
            raise ValueError("Este checkpoint esta na fila de downloads. Use um modelo disponivel enquanto baixa.")

        if self.pipe is not None:
            del self.pipe
            self.pipe = None
            self.active_lora_signature = None
            self.active_peft_layers = 0
            self.active_adapters_desc = "Nenhum"
            self.active_sampler = None
            self.ip_adapter_mode = None
            gc.collect()
            torch.cuda.empty_cache()

        t0 = time.time()
        ui_log(f"Carregando checkpoint base: {model_id} (CPU Offload={use_offload})")
        if model_id.endswith(".safetensors") or model_id.startswith("http"):
            ckpt_path = (
                download_with_curl(
                    model_id, CACHE_DIR,
                    civitai_token=self.civitai_token, civitai_red_token=self.civitai_red_token
                ) if model_id.startswith("http") else model_id
            )
            pipe = self._load_single_file_with_fallback(ckpt_path)
        elif model_id in ("RunDiffusion/Juggernaut-XL-v9", "SG161222/RealVisXL_V4.0",
                          "cagliostrolab/animagine-xl-3.1") or os.path.isdir(model_id) or cached_checkpoint(model_id):
            storage = CACHE_DIR
            if PERSIST_WEIGHTS and not os.path.isdir(model_id):
                if not os.path.isdir(os.path.dirname(DRIVE_OUTPUT_DIR)):
                    raise RuntimeError("Drive de pesos nao montado.")
                storage = os.path.join(DRIVE_OUTPUT_DIR, "pesos")
            from studio_download import prepare_repo
            local = model_id if os.path.isdir(model_id) else prepare_repo(model_id, storage)
            pipe = StableDiffusionXLPipeline.from_pretrained(
                local, dtype=self.dtype, local_files_only=True, use_safetensors=True
            )
        else:
            try:
                pipe = StableDiffusionXLPipeline.from_pretrained(
                    model_id, torch_dtype=self.dtype, variant="fp16", use_safetensors=True
                )
            except (OSError, ValueError):
                pipe = StableDiffusionXLPipeline.from_pretrained(
                    model_id, torch_dtype=self.dtype, use_safetensors=True
                )

        self._apply_vae_optimizations(pipe, use_vae_fp16_fix=eff_fp16_vae)
        if use_offload:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(self.device)

        self.pipe = pipe
        self.scheduler_base = dict(pipe.scheduler.config)
        self.model_id = model_id
        self.use_offload = use_offload
        self.use_vae_fp16_fix = eff_fp16_vae and pipe.vae is self.fp16_fix_vae
        self.active_sampler = None
        self.active_lora_signature = None
        self.active_peft_layers = 0
        self.active_adapters_desc = "Nenhum"
        self.ip_adapter_mode = None
        ui_log(f"Checkpoint pronto em {time.time() - t0:.1f}s.")
        return pipe

    def apply_scheduler(self, sampler_key: str):
        if self.pipe is None:
            return
        if self.active_sampler == sampler_key:
            return
        cfg = dict(self.scheduler_base)
        if sampler_key == "dpmpp_2m_karras":
            self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                cfg, use_karras_sigmas=True, algorithm_type="dpmsolver++"
            )
        elif sampler_key == "dpmpp_sde_karras":
            self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                cfg, use_karras_sigmas=True, algorithm_type="sde-dpmsolver++"
            )
        elif sampler_key == "euler_a":
            self.pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(cfg)
        elif sampler_key == "euler_trailing":
            self.pipe.scheduler = EulerDiscreteScheduler.from_config(
                cfg, timestep_spacing="trailing", use_karras_sigmas=False
            )
        self.active_sampler = sampler_key

    def _count_active_peft_layers(self, adapter_name: Optional[str] = None) -> Dict[str, int]:
        counts = {"unet": 0, "te1": 0, "te2": 0, "total": 0}
        if self.pipe is None:
            return counts
        comp_map = (("unet", "unet"), ("text_encoder", "te1"), ("text_encoder_2", "te2"))
        for attr_name, key_name in comp_map:
            comp = getattr(self.pipe, attr_name, None)
            if comp is None:
                continue
            for _, mod in comp.named_modules():
                lora_a = getattr(mod, "lora_A", None)
                if lora_a is None:
                    continue
                if isinstance(lora_a, (dict, torch.nn.ModuleDict)):
                    matched = (len(lora_a) > 0) if adapter_name is None else (adapter_name in lora_a)
                    if matched:
                        counts[key_name] += 1
                        counts["total"] += 1
        return counts

    def ensure_lora(self, accel_mode, custom_lora=None, custom_weight=.8, custom_label="", extras=()):
        if self.pipe is None:
            raise RuntimeError("Carregue o modelo primeiro.")
        specs = []
        if accel_mode in ("lightning_4", "lightning_8"):
            steps = accel_mode[-1]
            specs.append(("lightning", accel_mode, 1., f"Lightning {steps}p"))
        if custom_lora:
            specs.append(("custom", custom_lora, round(float(custom_weight), 3), custom_label or "LoRA"))
        for index, item in enumerate(extras, 2):
            specs.append((f"custom_{index}", item["source"], item["weight"], item["name"]))
        identity = tuple((key, src) for key, src, _, _ in specs)
        weights = tuple(w for _, _, w, _ in specs)
        signature = (identity, weights)
        names = [key for key, _ in identity]
        description = " + ".join(f"{name} ({w:g})" for _, _, w, name in specs) or "Nenhum"
        if signature == self.active_lora_signature:
            self.active_adapters_desc = description
            return f"Ativo: {description}"

        try:
            if not self.active_lora_signature or self.active_lora_signature[0] != identity:
                if self.active_lora_signature and self.active_lora_signature[0]:
                    self.pipe.unload_lora_weights()
                self.active_lora_signature = None
                for key, source, weight, name in specs:
                    ui_log(f"Carregando {name}")
                    if key == "lightning":
                        self.pipe.load_lora_weights(
                            "ByteDance/SDXL-Lightning", adapter_name=key,
                            weight_name=f"sdxl_lightning_{source[-1]}step_lora.safetensors")
                        continue
                    path = source
                    if source.startswith("http"):
                        from studio_core import download_with_curl
                        path = download_with_curl(source, LORA_CACHE_DIR, self.civitai_token, self.civitai_red_token)
                    if os.path.isfile(path) and path.endswith(".safetensors"):
                        info = inspect_safetensors_file(path)
                        if info["kind"].startswith("checkpoint"):
                            raise ValueError(f"{name} e um checkpoint. Selecione um LoRA.")
                        if not info["compatible_sdxl"] and info["kind"] != "unknown":
                            raise ValueError(f"{name} · {info['summary']}")
                    ui_log(f"Aplicando LoRA · {name}")
                    self.pipe.load_lora_weights(path, adapter_name=key)
                    counts = self._count_active_peft_layers(key)
                    if not counts["total"] and key not in self.pipe.get_active_adapters():
                        raise ValueError(f"{name} nao ativou nenhuma camada PEFT.")
                    ui_log(f"{name} · UNet {counts['unet']} · CLIP {counts['te1'] + counts['te2']}")
                self.active_peft_layers = self._count_active_peft_layers()["total"] if names else 0
            if names:
                self.pipe.set_adapters(names, adapter_weights=list(weights))
                if hasattr(self.pipe, "enable_lora"):
                    self.pipe.enable_lora()
        except Exception:
            self.active_lora_signature = None
            self.active_adapters_desc = "Nenhum"
            self.active_peft_layers = 0
            try:
                self.pipe.unload_lora_weights()
            except Exception:
                self.unload_all()
            raise
        self.active_lora_signature = signature
        self.active_adapters_desc = description
        ui_log(f"Adaptadores ativos: {description}")
        return f"Ativo: {description}"

    def ensure_ip_adapter(self, mode: Optional[str], scale: float = 0.65):
        if self.pipe is None:
            return
        if mode is None:
            if self.ip_adapter_mode is not None:
                try:
                    self.pipe.unload_ip_adapter()
                except Exception:
                    pass
                self.ip_adapter_mode = None
            return
        if self.ip_adapter_mode != mode:
            if self.ip_adapter_mode is not None:
                try:
                    self.pipe.unload_ip_adapter()
                except Exception:
                    pass
            if self.image_encoder is None:
                ui_log("Baixando ViT-H Image Encoder (h94/IP-Adapter)...")
                self.image_encoder = CLIPVisionModelWithProjection.from_pretrained(
                    "h94/IP-Adapter", subfolder="models/image_encoder", torch_dtype=self.dtype
                )
                self.feature_extractor = CLIPImageProcessor()
            if not self.use_offload:
                self.image_encoder.to("cuda")
            self.pipe.register_modules(
                image_encoder=self.image_encoder,
                feature_extractor=self.feature_extractor,
            )
            weight_name = (
                "ip-adapter-plus-face_sdxl_vit-h.safetensors"
                if mode == "face"
                else "ip-adapter-plus_sdxl_vit-h.safetensors"
            )
            ui_log(f"Carregando IP-Adapter: {weight_name}")
            self.pipe.load_ip_adapter(
                "h94/IP-Adapter", subfolder="sdxl_models", weight_name=weight_name,
                image_encoder_folder=None
            )
            if self.use_offload:
                self.pipe.enable_model_cpu_offload()
            self.ip_adapter_mode = mode
        self.pipe.set_ip_adapter_scale(float(scale))

    def get_img2img_pipe(self):
        from diffusers import AutoPipelineForImage2Image
        sub = AutoPipelineForImage2Image.from_pipe(self.pipe)
        if self.ip_adapter_mode is not None and self.image_encoder is not None:
            sub.register_modules(image_encoder=self.image_encoder, feature_extractor=self.feature_extractor)
        if self.use_offload:
            sub.enable_model_cpu_offload()
        return sub

    def get_inpaint_pipe(self):
        from diffusers import AutoPipelineForInpainting
        sub = AutoPipelineForInpainting.from_pipe(self.pipe)
        if self.ip_adapter_mode is not None and self.image_encoder is not None:
            sub.register_modules(image_encoder=self.image_encoder, feature_extractor=self.feature_extractor)
        if self.use_offload:
            sub.enable_model_cpu_offload()
        return sub


ENGINE = StudioEngine()


# Prompt encoding (long prompts)
def _chunk_ids(tokenizer, text: str, max_chunks: int) -> List[List[int]]:
    bos = tokenizer.bos_token_id
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    ids = tokenizer(text, add_special_tokens=False, truncation=False).input_ids
    max_tokens = max_chunks * 75
    ids = ids[:max_tokens]
    chunks = [ids[i:i+75] for i in range(0, len(ids), 75)] or [[]]
    while len(chunks) < max_chunks:
        chunks.append([])
    return [[bos] + c + [eos] + [pad]*(75-len(c)) for c in chunks[:max_chunks]]


def estimate_prompt_tokens(pipe, prompt: str, negative_prompt: str = "") -> Dict:
    p, n = (prompt or "").strip(), (negative_prompt or "").strip()
    if pipe and hasattr(pipe, "tokenizer") and hasattr(pipe, "tokenizer_2"):
        try:
            pos_tok = max(len(pipe.tokenizer(p, add_special_tokens=False, truncation=False).input_ids),
                          len(pipe.tokenizer_2(p, add_special_tokens=False, truncation=False).input_ids))
            neg_tok = max(len(pipe.tokenizer(n, add_special_tokens=False, truncation=False).input_ids),
                          len(pipe.tokenizer_2(n, add_special_tokens=False, truncation=False).input_ids))
            chunks = min(max(math.ceil(max(pos_tok, neg_tok, 1)/75), 1), MAX_PROMPT_CHUNKS)
            return {"estimated": False, "pos": pos_tok, "neg": neg_tok, "chunks": chunks, "max_tokens": MAX_PROMPT_CHUNKS*75}
        except Exception:
            pass
    pos_est = int(len(p.replace(",", " , ").split()) * 1.15) if p else 0
    neg_est = int(len(n.replace(",", " , ").split()) * 1.15) if n else 0
    chunks = min(max(math.ceil(max(pos_est, neg_est, 1)/75), 1), MAX_PROMPT_CHUNKS)
    return {"estimated": True, "pos": pos_est, "neg": neg_est, "chunks": chunks, "max_tokens": MAX_PROMPT_CHUNKS*75}


def build_prompt_kwargs(pipe, prompt: str, negative_prompt: str, cfg: float) -> Dict:
    prompt = (prompt or "").strip()
    negative_prompt = (negative_prompt or "").strip()
    try:
        n1 = len(pipe.tokenizer(prompt, add_special_tokens=False, truncation=False).input_ids)
        n2 = len(pipe.tokenizer_2(prompt, add_special_tokens=False, truncation=False).input_ids)
        chunks = max(n1, n2, 1)
    except Exception:
        chunks = max(len(prompt.split()) * 1.15, 1)
    chunks = min(math.ceil(chunks / 75), MAX_PROMPT_CHUNKS)

    prompt_embeds_list, pooled_list = [], []
    neg_embeds_list, neg_pooled_list = [], []

    for i in range(chunks):
        start, end = i*75, (i+1)*75
        p_chunk = prompt[start:end] if i < len(prompt) else ""
        n_chunk = negative_prompt[start:end] if i < len(negative_prompt) else ""

        with torch.no_grad():
            pos_emb, pos_pool = pipe.encode_prompt(p_chunk, prompt_2=p_chunk, device=pipe.device)
            prompt_embeds_list.append(pos_emb)
            pooled_list.append(pos_pool)
            if cfg > 1:
                neg_emb, neg_pool = pipe.encode_prompt(n_chunk, prompt_2=n_chunk, device=pipe.device)
                neg_embeds_list.append(neg_emb)
                neg_pooled_list.append(neg_pool)

    prompt_embeds = torch.cat(prompt_embeds_list, dim=1)
    pooled_prompt_embeds = torch.cat(pooled_list, dim=1)
    kwargs = {"prompt_embeds": prompt_embeds, "pooled_prompt_embeds": pooled_prompt_embeds}
    if cfg > 1:
        kwargs["negative_prompt_embeds"] = torch.cat(neg_embeds_list, dim=1)
        kwargs["negative_pooled_prompt_embeds"] = torch.cat(neg_pooled_list, dim=1)
    return kwargs