from collections import deque
import gc
import hashlib
import requests
from studio_download import DOWNLOADS, fetch, prepare_repo, report, repo_folder, repo_ready
from pathlib import Path
import json
import logging
import math
import os
import re
import shutil
import subprocess
import threading
import time
import zipfile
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

# Diretorios e logs estruturados
ROOT_DIR = os.environ.get("DOLLY_ROOT", "/content")
DEFAULT_OUTPUT_DIR = os.path.join(ROOT_DIR, "studio_outputs")
DRIVE_OUTPUT_DIR = os.path.join(ROOT_DIR, "drive/MyDrive/StudioSDXL_Outputs")
CACHE_DIR = os.path.join(ROOT_DIR, "studio_cache")
LORA_CACHE_DIR = os.path.join(CACHE_DIR, "loras")
SDXL_BASE_REPO = "stabilityai/stable-diffusion-xl-base-1.0"
VAE_FP16_FIX_REPO = "madebyollin/sdxl-vae-fp16-fix"
MAX_PROMPT_CHUNKS = 8  # Ate 8 blocos x 75 tokens = 600 tokens uteis sem truncamento

os.makedirs(DEFAULT_OUTPUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(LORA_CACHE_DIR, exist_ok=True)

LOG_PATH = os.path.join(DEFAULT_OUTPUT_DIR, "studio.log")
UI_LOG_BUFFER: deque = deque(maxlen=120)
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
# Remove handlers de memoria antigos criados antes de importlib.reload()
logger.handlers = [h for h in logger.handlers if not getattr(h, "_studio_mem_handler", False)]
logger.addHandler(_MemoryLogHandler())


def ui_log(message: str, level: str = "INFO"):
    lvl = getattr(logging, level.upper(), logging.INFO)
    logger.log(lvl, message)


def get_recent_logs(max_lines: int = 35) -> str:
    with _UI_LOG_LOCK:
        lines = list(UI_LOG_BUFFER)[-max_lines:]
    return "\n".join(lines) if lines else "Aguardando eventos..."


def clear_ui_logs() -> str:
    with _UI_LOG_LOCK:
        UI_LOG_BUFFER.clear()
    ui_log("Log em tempo real limpo.")
    return get_recent_logs()


_jobs = {}
_job_lock = threading.Lock()


def start_job(session):
    with _job_lock:
        cancel = threading.Event()
        _jobs[session] = cancel
        return cancel


def stop_job(session):
    with _job_lock:
        cancel = _jobs.get(session)
        if cancel is None:
            return False
        cancel.set()
        return True


def finish_job(session, cancel):
    with _job_lock:
        if _jobs.get(session) is cancel:
            del _jobs[session]



PERSIST_WEIGHTS = os.getenv("DOLLY_PESOS_DRIVE") == "1"
_TRANSLATION_CACHE: Dict[str, str] = {}

RESOLUTIONS = {
    "sq_1024": (1024, 1024),
    "port_896": (896, 1152),
    "feed_896": (896, 1088),
    "story_768": (768, 1344),
    "land_1152": (1152, 896),
    "dslr_1216": (1216, 832),
    "cine_1344": (1344, 768),
    "custom": (1024, 1024),
}
RESOLUTION_CHOICES = [
    ("Quadrado · 1024²", "sq_1024"),
    ("Retrato 3:4 (896x1152)", "port_896"),
    ("Feed Vertical 4:5 (896x1088)", "feed_896"),
    ("Stories 9:16 (768x1344)", "story_768"),
    ("Paisagem 4:3 (1152x896)", "land_1152"),
    ("Câmera DSLR 3:2 (1216x832)", "dslr_1216"),
    ("Cinema 16:9 (1344x768)", "cine_1344"),
    ("Personalizado", "custom"),
]

SAMPLER_CHOICES = [
    ("DPM++ 2M Karras (Padrão)", "dpmpp_2m_karras"),
    ("DPM++ 2M SDE Karras (Textura / Foto)", "dpmpp_sde_karras"),
    ("Euler a (Criativo / Ilustração)", "euler_a"),
    ("Euler Trailing (Lightning)", "euler_trailing"),
]

ACCEL_CHOICES = [
    ("Desativado (Qualidade máxima)", "none"),
    ("SDXL-Lightning 4 Passos (Turbo)", "lightning_4"),
    ("SDXL-Lightning 8 Passos (Rápido)", "lightning_8"),
]

QUALITY_PROFILE_CHOICES = [
    ("Turbo 4p (Rascunho)", "turbo_4"),
    ("Rápido 8p (Teste)", "fast_8"),
    ("Prévia · 16 passos", "preview"),
    ("Padrão (28p)", "balanced"),
    ("Alta + Face Fix (38p)", "quality"),
    ("Manual", "manual"),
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
            "GPU CUDA não detectada. Vá em 'Tempo de execução -> Alterar tipo de tempo de execução', "
            "selecione GPU T4 ou L4 e execute o Launcher novamente."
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


_GOOGLE_TR_COOLDOWN_UNTIL: float = 0.0
_PT_DIACRITIC_RE = re.compile(r"[áàâãéêíóôõúçÁÀÂÃÉÊÍÓÔÕÚÇ]")
# Apenas palavras estritamente portuguesas (sem cognatos identicos ao ingles como natural/camera)
_PT_WORD_RE = re.compile(
    r"\b("
    r"com|sem|para|pelo|pela|pelos|pelas|uma|uns|umas|dos|das|nos|nas|num|numa|na|ao|aos|"
    r"seu|sua|seus|suas|este|esta|esse|essa|aquele|aquela|entre|sobre|perto|longe|onde|como|muito|pouco|"
    r"mulher|homem|jovem|menina|menino|garota|garoto|crianca|idoso|idosa|pessoa|pessoas|personagem|"
    r"cabelo|cabelos|olho|olhos|rosto|pele|boca|labios|sorriso|sorrindo|olhando|"
    r"sentada|sentado|andando|correndo|segurando|vestindo|usando|encostada|encostado|deitada|deitado|"
    r"praia|rua|cidade|noite|dia|tarde|manha|chuva|vento|luz|luzes|sombra|sombras|fundo|"
    r"gato|gata|gatos|cachorro|cachorros|dormindo|jardim|carro|moto|casa|quarto|sala|janela|porta|floresta|arvore|arvores|mar|agua|ceu|nuvens|asfalto|"
    r"camisa|camiseta|jaqueta|casaco|vestido|calca|saia|biquini|oculos|chapeu|sapato|tenis|roupa|roupas|"
    r"braco|bracos|mao|maos|perna|pernas|corpo|cruzados|cruzadas|"
    r"vermelho|vermelha|azul|verde|amarelo|amarela|preto|preta|branco|branca|cinza|roxo|roxa|prata|dourado|dourada|"
    r"escuro|escura|claro|clara|longo|longa|curto|curta|grande|pequeno|pequena|molhado|molhada|"
    r"cena|cenario|ambiente|foto|fotografia|retrato|desenho|estilo|lente|iluminacao|angulo|foco|desfocado|"
    r"realista|bonito|bonita|lindo|linda|feliz|triste|serio|seria|bravo|brava|urbano|urbana"
    r")\b",
    re.IGNORECASE,
)


def _looks_portuguese(text: str) -> bool:
    """Detecta se o texto contem portugues (evita gastar requisicoes com presets/prompts ja em ingles)."""
    t = (text or "").strip()
    if not t:
        return False
    if _PT_DIACRITIC_RE.search(t):
        return True
    return bool(_PT_WORD_RE.search(t))


def _translate_via_providers(items: List[str]) -> Tuple[List[str], str]:
    """Uma requisição curta por lote. Falhas não bloqueiam a difusão."""
    global _GOOGLE_TR_COOLDOWN_UNTIL
    if time.time() < _GOOGLE_TR_COOLDOWN_UNTIL:
        raise RuntimeError("Tradutor em pausa após falha de rede")
    try:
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
    except (requests.RequestException, ValueError, IndexError, TypeError):
        _GOOGLE_TR_COOLDOWN_UNTIL = time.time() + 30
    if len(items) == 1 and len(items[0].encode()) <= 500:
        try:
            r = requests.get("https://api.mymemory.translated.net/get",
                             params={"q": items[0], "langpair": "pt|en"}, timeout=(2, 3))
            data = r.json()
            if data.get("responseStatus") == 200 and not data.get("quotaFinished"):
                return [data["responseData"]["translatedText"]], "MyMemory"
        except (requests.RequestException, KeyError, ValueError, TypeError):
            pass
    raise RuntimeError("Sem resposta válida do tradutor")


def translate_batch_pt_en(texts: List[str], force=False) -> List[str]:
    """Traduz uma lista de blocos PT->EN em 1 chamada, pulando blocos ja em ingles e usando cache."""
    results = [(t or "").strip() for t in texts]
    pending_indices: List[int] = []
    pending_texts: List[str] = []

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
        changes = 0
        for idx, orig, tr in zip(pending_indices, pending_texts, translated_list):
            final_tr = (tr or orig).strip()
            _TRANSLATION_CACHE[orig] = final_tr
            results[idx] = final_tr
            if final_tr.lower() != orig.lower():
                changes += 1
        if changes > 0:
            ui_log(f"Tradutor PT->EN ({provider}): {changes} bloco(s) traduzido(s) em lote.")
        return results
    except ImportError:
        ui_log(
            "Tradutor indisponível: pacote 'deep-translator' não instalado. Reinicie o Launcher.",
            "WARNING",
        )
        return results
    except Exception as exc:
        ui_log(f"Tradutor indisponível no momento (mantido texto original): {str(exc)[:180]}", "WARNING")
        return results


def translate_text_pt_en(text: str) -> str:
    """Wrapper unitario sobre translate_batch_pt_en."""
    return translate_batch_pt_en([text])[0]


def _build_safe_cache_filename(url: str, default_ext: str = ".safetensors") -> str:
    parsed = urlparse(url)
    params = sorted((k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True)
                    if k.lower() not in {"token", "api_key", "access_token"})
    origin = parsed._replace(query=urlencode(params), fragment="").geturl()
    key = hashlib.sha256(origin.encode()).hexdigest()[:24]
    stem = os.path.basename(parsed.path.rstrip("/")).removesuffix(default_ext)
    return f"{re.sub(r'[^a-zA-Z0-9._-]', '_', stem)[:70]}_{key}{default_ext}"


def resolve_civitai_url_and_token(
    url: str,
    civitai_token: str = "",
    civitai_red_token: str = "",
) -> Tuple[str, str, str]:
    """Roteia automaticamente a API key certa para civitai.com vs civitai.red."""
    url_clean = url.strip()
    parsed = urlparse(url_clean)
    host = parsed.hostname if parsed.scheme == "https" else ""
    tok_com = (civitai_token or os.environ.get("CIVITAI_TOKEN", "")).strip()
    tok_red = (civitai_red_token or os.environ.get("CIVITAI_RED_TOKEN", "")).strip()

    if host in {"civitai.red", "www.civitai.red"}:
        chosen = tok_red or tok_com
        secret_name = "CIVITAI_RED_TOKEN"
        if "token=" not in url_clean and chosen:
            sep = "&" if "?" in url_clean else "?"
            url_clean = f"{url_clean}{sep}token={chosen}"
        return url_clean, chosen, secret_name

    if host in {"civitai.com", "www.civitai.com"}:
        chosen = tok_com
        secret_name = "CIVITAI_TOKEN"
        if "token=" not in url_clean and chosen:
            sep = "&" if "?" in url_clean else "?"
            url_clean = f"{url_clean}{sep}token={chosen}"
        return url_clean, chosen, secret_name

    return url_clean, "", ""


def weights_root():
    return os.path.join(DRIVE_OUTPUT_DIR, "pesos") if PERSIST_WEIGHTS else CACHE_DIR


def normalize_download(url):
    return url.replace("/blob/", "/resolve/", 1) if urlparse(url).hostname == "huggingface.co" else url


def checkpoint_target(source):
    if source.startswith("http"):
        directory = Path(weights_root()) / "checkpoints" if PERSIST_WEIGHTS else Path(CACHE_DIR)
        return directory / _build_safe_cache_filename(normalize_download(source))
    if os.path.isdir(source) or source.endswith(".safetensors") or os.path.isabs(source):
        return Path(source)
    return repo_folder(source, weights_root())


def cached_checkpoint(source):
    target = checkpoint_target(source)
    if target.is_file():
        return target.stat().st_size > 0
    if target.is_dir():
        return (target / "model_index.json").is_file() if os.path.isdir(source) else repo_ready(target)
    return False


def download_checkpoint(source, token="", red_token=""):
    """Somente disco. Não chama from_pretrained, nem altera o motor ativo."""
    if PERSIST_WEIGHTS and not os.path.isdir(os.path.dirname(DRIVE_OUTPUT_DIR)):
        raise RuntimeError("Monte o Drive ou desative PESOS_NO_DRIVE.")
    if source.startswith("http"):
        path = download_with_curl(source, CACHE_DIR, token, red_token)
        report("Validando checkpoint SDXL")
        info = inspect_safetensors_file(path)
        if info["kind"] != "unknown" and (not info["compatible_sdxl"] or not info["kind"].startswith("checkpoint")):
            raise ValueError("Arquivo incompatível com checkpoint SDXL. " + info["summary"])
        return f"{os.path.getsize(path)/1e9:.2f} GB em disco"
    if os.path.isabs(source) or source.endswith(".safetensors") or os.path.isdir(source):
        if not cached_checkpoint(source):
            raise ValueError("Arquivo ou diretório local indisponível.")
        return "Arquivo local"
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", source):
        raise ValueError("Use um link direto ou o identificador autor/modelo do Hugging Face.")
    folder = Path(prepare_repo(source, weights_root()))
    manifest = json.loads((folder / ".ready.json").read_text(encoding="utf-8"))
    return f"{sum(manifest.values())/1e9:.2f} GB em disco"


def download_with_curl(
    url: str,
    dest_dir: str,
    civitai_token: str = "",
    civitai_red_token: str = "",
    default_ext: str = ".safetensors",
) -> str:
    """Baixa pesos com retomada HTTP em links diretos."""
    url = normalize_download(url)
    url_final, _, secret_name = resolve_civitai_url_and_token(
        url, civitai_token=civitai_token, civitai_red_token=civitai_red_token
    )

    os.makedirs(dest_dir, exist_ok=True)
    fname = _build_safe_cache_filename(url_final, default_ext=default_ext)
    local_path = os.path.join(dest_dir, fname)

    if PERSIST_WEIGHTS:
        if not os.path.isdir(os.path.dirname(DRIVE_OUTPUT_DIR)):
            raise RuntimeError("Monte o Drive ou desative PESOS_NO_DRIVE no Launcher.")
        folder = "loras" if dest_dir == LORA_CACHE_DIR else "checkpoints"
        dest_dir = os.path.join(DRIVE_OUTPUT_DIR, "pesos", folder)
        os.makedirs(dest_dir, exist_ok=True)
        local_path = os.path.join(dest_dir, fname)
    if os.path.isfile(local_path):
        try:
            with safe_open(local_path, framework="pt", device="cpu") as sf:
                if sf.keys():
                    ui_log(f"Usando cache {'Drive' if PERSIST_WEIGHTS else 'Colab'}: {fname}")
                    return local_path
        except Exception:
            ui_log(f"Cache ilegível. Baixando novamente {fname}.", "WARNING")
    ui_log(f"Baixando {fname}...")
    fetch(url_final, local_path, fname[:44], headers={"User-Agent": "Mozilla/5.0"})
    ui_log(f"Download validado: {fname} ({os.path.getsize(local_path) / 2**20:.1f} MB)")
    return local_path


def _extract_top_tags_from_metadata(meta: Dict[str, str], limit: int = 8) -> List[str]:
    tags: List[str] = []
    for direct_key in ("modelspec.trigger_words", "ss_trigger_words", "trigger_words"):
        raw = meta.get(direct_key)
        if raw:
            for item in str(raw).split(","):
                t = item.strip()
                if t and t not in tags:
                    tags.append(t)

    # Frequência de tags de treinamento não identifica palavras de ativação.
    return tags[:limit]


def infer_sdxl_family(base_model_hint: str, trigger_words: Optional[List[str]] = None, filename: str = "") -> str:
    """Infere familia SDXL (Pony / Illustrious / NoobAI / SDXL 1.0) a partir dos metadados."""
    combined = f"{base_model_hint or ''} {filename or ''}".lower()
    tags_low = " ".join(trigger_words or []).lower()

    if any(k in combined for k in ("pony", "autismmix", "pdxl", "tponynai")) or "score_9" in tags_low:
        return "Pony"
    if any(k in combined for k in ("noobai", "noob_ai", "noob-xl", "noobxl", "vpred_noob")):
        return "NoobAI"
    if any(k in combined for k in ("illustrious", "ilxl", "wai-nsfw", "wai_nsfw", "hassaku_xl_illustrious", "rouwei")):
        return "Illustrious"
    if any(
        k in combined
        for k in (
            "sd_xl_base",
            "sdxl",
            "juggernaut",
            "realvis",
            "animagine",
            "dreamshaperxl",
            "protovision",
            "copax",
            "stable-diffusion-xl",
        )
    ):
        return "SDXL 1.0"
    return "Não identificada"


def inspect_safetensors_file(file_path: str) -> Dict[str, Any]:
    """Inspeciona cabeçalho de um arquivo .safetensors sem carregar pesos na RAM/VRAM."""
    info: Dict[str, Any] = {
        "path": file_path,
        "size_mb": round(os.path.getsize(file_path) / (1024 * 1024), 1),
        "kind": "unknown",
        "compatible_sdxl": False,
        "family": "Não identificada",
        "has_clip_l": False,
        "has_clip_g": False,
        "has_vae": False,
        "base_model_hint": "",
        "trigger_words": [],
        "summary": "",
    }
    try:
        with safe_open(file_path, framework="pt", device="cpu") as f:
            keys = list(f.keys())
            meta = f.metadata() or {}
    except Exception as exc:
        info["kind"] = "corrupted"
        info["summary"] = f"Arquivo .safetensors inválido ou corrompido: {exc}"
        return info

    info["base_model_hint"] = (
        meta.get("ss_sd_model_name")
        or meta.get("ss_base_model_version")
        or meta.get("modelspec.architecture")
        or ""
    )
    info["trigger_words"] = _extract_top_tags_from_metadata(meta)
    info["family"] = infer_sdxl_family(
        info["base_model_hint"], info["trigger_words"], os.path.basename(file_path)
    )

    key_sample = keys[:400]
    joined = "\n".join(key_sample)

    # Deteccao de arquiteturas incompativeis (FLUX, SD3, Z-Image/Lumina, Anima/DiT)
    is_flux_or_dit = any(
        k.startswith(("double_blocks.", "single_blocks.", "lora_transformer_", "transformer.single_transformer_blocks"))
        or ".double_blocks." in k
        or "joint_blocks." in k
        or "cap_embedder." in k
        for k in keys
    )
    if is_flux_or_dit:
        info["kind"] = "incompatible_dit"
        info["compatible_sdxl"] = False
        info["summary"] = "Arquitetura incompatível (FLUX / SD3 / Z-Image / Anima). Este estúdio suporta apenas SDXL / Illustrious / NoobAI / Pony."
        return info

    is_lycoris = any((".hada_w" in k or ".lokr_w" in k or ".dora_scale" in k) for k in keys)
    is_lora = any(
        (
            "lora_down" in k
            or "lora_up" in k
            or "lora_A" in k
            or "lora_B" in k
            or k.startswith(("lora_unet_", "lora_te1_", "lora_te2_", "lora_te_"))
        )
        for k in keys
    )
    has_base_unet = any(
        k.startswith(("model.diffusion_model.input_blocks.", "unet.down_blocks."))
        and "lora" not in k
        for k in keys
    )

    if (is_lora or is_lycoris) and not has_base_unet:
        is_sdxl_lora = any(
            (
                "lora_te2_" in k
                or "text_encoder_2" in k
                or "label_emb" in k
                or "add_embedding" in k
                or "input_blocks_4_1_transformer_blocks_1" in k
                or "down_blocks_1_attentions_0_transformer_blocks_1" in k
            )
            for k in keys
        )
        base_hint_low = info["base_model_hint"].lower()
        if any(tag in base_hint_low for tag in ("sdxl", "xl", "illustrious", "noob", "pony")):
            is_sdxl_lora = True

        if not is_sdxl_lora and ("lora_te_" in joined or info["size_mb"] < 200):
            try:
                with safe_open(file_path, framework="pt", device="cpu") as f:
                    for k in keys:
                        if "attn2_to_k.lora_down.weight" in k or "attn2.to_k.lora_A.weight" in k:
                            shape = f.get_slice(k).get_shape()
                            if len(shape) == 2 and shape[1] == 2048:
                                is_sdxl_lora = True
                            elif len(shape) == 2 and shape[1] == 768:
                                is_sdxl_lora = False
                            break
            except Exception:
                pass

        if is_lycoris:
            info["kind"] = "lora_lycoris"
            info["compatible_sdxl"] = False
            info["summary"] = (
                "Arquivo LyCORIS (LoHa/LoKr/DoRA) detectado. O carregador nativo Diffusers/PEFT "
                "suporta apenas LoRA padrão (SDXL/Illustrious/NoobAI/Pony)."
            )
            return info

        if is_sdxl_lora:
            info["kind"] = "lora_sdxl"
            info["compatible_sdxl"] = True
            info["summary"] = f"LoRA SDXL válido ({info['size_mb']} MB | Família: {info['family']})."
        else:
            info["kind"] = "lora_sd15"
            info["compatible_sdxl"] = False
            info["summary"] = "LoRA de SD 1.5 detectado (incompatível com modelos base SDXL)."
        return info

    if has_base_unet:
        has_sdxl_marker = any(
            (
                "conditioner.embedders.1" in k
                or "model.diffusion_model.label_emb" in k
                or "text_encoder_2" in k
                or "unet.add_embedding" in k
            )
            for k in keys
        )
        if not has_sdxl_marker:
            info["kind"] = "checkpoint_sd15"
            info["compatible_sdxl"] = False
            info["summary"] = "Checkpoint SD 1.5 detectado (incompatível com pipeline SDXL)."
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
            info["summary"] = (
                f"Checkpoint SDXL sem CLIP embutido ({info['size_mb']} MB) — "
                "o estúdio injetará automaticamente os Text Encoders padrão do SDXL 1.0."
            )
        return info

    info["kind"] = "unknown"
    info["summary"] = f"Formato de .safetensors não reconhecido ({info['size_mb']} MB)."
    return info


def get_disk_usage_text(path: str = "/content") -> str:
    try:
        total, used, free = shutil.disk_usage(path)
        cache_bytes = 0
        for root, _, files in os.walk(CACHE_DIR):
            for fn in files:
                fp = os.path.join(root, fn)
                if os.path.isfile(fp):
                    cache_bytes += os.path.getsize(fp)
        return (
            f"Disco livre: {free / (1024**3):.1f} GB / {total / (1024**3):.1f} GB "
            f"| Cache de modelos: {cache_bytes / (1024**3):.2f} GB"
        )
    except Exception:
        return "Disco: indisponível"


def clear_disk_cache() -> str:
    with DOWNLOADS.lock:
        if DOWNLOADS.busy():
            return "Há downloads em andamento. Aguarde ou cancele antes de limpar o cache."
        return _clear_local_files()


def _clear_local_files():
    removed = 0
    freed = 0
    for root, _, files in os.walk(CACHE_DIR):
        for fn in files:
            fp = os.path.join(root, fn)
            if os.path.isfile(fp):
                freed += os.path.getsize(fp)
                os.remove(fp)
                removed += 1
    msg = (
        f"Cache de disco limpo: {removed} arquivo(s) removido(s), "
        f"{freed / (1024**3):.2f} GB liberados. Seus links na Biblioteca foram mantidos."
    )
    ui_log(msg)
    return msg


class StudioEngine:
    """Gerencia ciclo de vida de checkpoints, LoRAs multi-adapter, IP-Adapter, VAE e VRAM."""

    def __init__(self):
        self.gpu_name, self.vram_gb, self.dtype = check_cuda()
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
        ui_log(
            f"Motor inicializado: {self.gpu_name} ({self.vram_gb:.1f} GB) | "
            f"Precisão: {str(self.dtype).replace('torch.', '')} | "
            f"CPU Offload sugerido: {'LIGADO (T4/<=16GB)' if self.recommended_offload else 'DESLIGADO (L4/24GB+)'}"
        )

    def set_civitai_token(self, token: str) -> str:
        clean = (token or "").strip()
        self.civitai_token = clean
        if clean:
            os.environ["CIVITAI_TOKEN"] = clean
            masked = f"...{clean[-4:]}" if len(clean) >= 4 else "***"
            msg = f"Token Civitai (.com) aplicado nesta sessão ({masked})."
        else:
            os.environ.pop("CIVITAI_TOKEN", None)
            msg = "Token Civitai (.com) removido da sessão."
        ui_log(msg)
        return msg

    def set_civitai_red_token(self, token: str) -> str:
        clean = (token or "").strip()
        self.civitai_red_token = clean
        if clean:
            os.environ["CIVITAI_RED_TOKEN"] = clean
            masked = f"...{clean[-4:]}" if len(clean) >= 4 else "***"
            msg = f"Token Civitai (.red) aplicado nesta sessão ({masked})."
        else:
            os.environ.pop("CIVITAI_RED_TOKEN", None)
            msg = "Token Civitai (.red) removido da sessão."
        ui_log(msg)
        return msg

    def _mask_token(self, tok: str) -> str:
        if not tok:
            return "Não configurado"
        return f"OK (***{tok[-4:]})" if len(tok) >= 4 else "OK"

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

    def get_status_text(self) -> str:
        alloc = torch.cuda.memory_allocated(0) / (1024 ** 3)
        res = torch.cuda.memory_reserved(0) / (1024 ** 3)
        tok_com = self.civitai_token or os.environ.get("CIVITAI_TOKEN", "").strip()
        tok_red = self.civitai_red_token or os.environ.get("CIVITAI_RED_TOKEN", "").strip()
        if self.device == "cpu":
            vae_mode = "CPU de teste"
        elif self.dtype == torch.float16:
            vae_mode = "FP16-Fix (T4 rápido)" if self.use_vae_fp16_fix else "Nativo + upcast auto (T4)"
        else:
            vae_mode = "bfloat16 nativo (L4)"
        return (
            f"GPU: {self.gpu_name} | Precisão: {str(self.dtype).replace('torch.', '')} | VAE: {vae_mode}\n"
            f"VRAM: {alloc:.2f} GB alocada / {res:.2f} GB reservada (Total: {self.vram_gb:.1f} GB)\n"
            f"{get_disk_usage_text()}\n"
            f"Modelo ativo: {self.model_id or 'Nenhum (carrega sob demanda)'} | CPU Offload: {self.use_offload}\n"
            f"Adaptadores/LoRA: {self.active_adapters_desc} (Camadas PEFT ativas: {self.active_peft_layers})\n"
            f"IP-Adapter: {self.ip_adapter_mode or 'Descarregado'}\n"
            f"Civitai .com: {self._mask_token(tok_com)} | Civitai .red: {self._mask_token(tok_red)}\n"
            f"Pasta de saída: {self.output_dir}"
        )

    def set_drive_mode(self, enable: bool) -> str:
        if enable:
            if not os.path.exists("/content/drive/MyDrive"):
                return (
                    "Google Drive não está montado nesta sessão. "
                    "Marque 'MONTAR_GOOGLE_DRIVE' no Launcher ou rode drive.mount('/content/drive')."
                )
            os.makedirs(DRIVE_OUTPUT_DIR, exist_ok=True)
            self.output_dir = DRIVE_OUTPUT_DIR
            self.use_drive = True
            msg = f"Salvamento automático no Google Drive ATIVADO: {self.output_dir}"
        else:
            self.output_dir = DEFAULT_OUTPUT_DIR
            self.use_drive = False
            msg = f"Salvamento local restaurado: {self.output_dir}"
        ui_log(msg)
        return msg

    def _apply_vae_optimizations(self, pipe, use_vae_fp16_fix: bool = False):
        if not hasattr(pipe, "vae") or pipe.vae is None:
            return
        # Na T4 (float16): nunca forcar vae.to(float32) manualmente (causa erro c10::Half vs float).
        # Modo padrao: mantem VAE nativo em float16 com force_upcast=True gerenciado pelo diffusers.
        # Modo opcional: carrega sdxl-vae-fp16-fix em float16 puro (mais rapido, sem upcast).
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
                    ui_log(f"Falha ao carregar VAE FP16-Fix (usando VAE nativo): {exc}", "WARNING")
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
        if self.pipe is not None:
            del self.pipe
            self.pipe = None
        if self.image_encoder is not None:
            del self.image_encoder
            self.image_encoder = None
        if self.fp16_fix_vae is not None:
            del self.fp16_fix_vae
            self.fp16_fix_vae = None
        self.model_id = None
        self.active_lora_signature = None
        self.active_peft_layers = 0
        self.active_adapters_desc = "Nenhum"
        self.active_sampler = None
        self.ip_adapter_mode = None
        gc.collect()
        torch.cuda.empty_cache()
        ui_log("VRAM limpa e todos os modelos foram descarregados.")
        return "Todos os modelos foram descarregados e a VRAM foi limpa."

    def _load_single_file_with_fallback(self, ckpt_path: str) -> StableDiffusionXLPipeline:
        meta_info = inspect_safetensors_file(ckpt_path)
        kind = meta_info["kind"]
        if kind in ("lora_sdxl", "lora_sd15", "lora_lycoris"):
            raise ValueError(
                f"Este arquivo é um LoRA ({meta_info['size_mb']} MB), não um Checkpoint Base! "
                "Cadastre este link na seção de LoRAs da Aba 5 (Biblioteca)."
            )
        if not meta_info["compatible_sdxl"] and kind not in ("unknown",):
            raise ValueError(meta_info["summary"])

        extra_kwargs: Dict[str, Any] = {}
        if not meta_info["has_clip_l"]:
            ui_log("Checkpoint sem CLIP-L embutido — injetando text_encoder padrão SDXL 1.0.")
            extra_kwargs["text_encoder"] = CLIPTextModel.from_pretrained(
                SDXL_BASE_REPO, subfolder="text_encoder", torch_dtype=self.dtype
            )
        if not meta_info["has_clip_g"]:
            ui_log("Checkpoint sem CLIP-G embutido — injetando text_encoder_2 padrão SDXL 1.0.")
            extra_kwargs["text_encoder_2"] = CLIPTextModelWithProjection.from_pretrained(
                SDXL_BASE_REPO, subfolder="text_encoder_2", torch_dtype=self.dtype
            )
        if kind in ("checkpoint_sdxl", "checkpoint_sdxl_no_clip") and not meta_info["has_vae"]:
            ui_log("Checkpoint sem VAE embutido — injetando VAE padrão SDXL 1.0.")
            extra_kwargs["vae"] = AutoencoderKL.from_pretrained(
                SDXL_BASE_REPO, subfolder="vae", torch_dtype=self.dtype
            )

        try:
            return StableDiffusionXLPipeline.from_single_file(
                ckpt_path,
                torch_dtype=self.dtype,
                use_safetensors=True,
                **extra_kwargs,
            )
        except Exception as exc:
            err_name = type(exc).__name__
            if "SingleFileComponentError" in err_name or "CLIPTextModel" in str(exc):
                ui_log(f"Retry com fallback explícito de CLIP/VAE devido a: {exc}", "WARNING")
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
                    ckpt_path,
                    torch_dtype=self.dtype,
                    use_safetensors=True,
                    text_encoder=te1,
                    text_encoder_2=te2,
                    vae=vae,
                )
            raise

    def ensure_base_model(
        self, model_id: str, use_offload: bool, use_vae_fp16_fix: bool = False
    ) -> StableDiffusionXLPipeline:
        eff_fp16_vae = bool(use_vae_fp16_fix) and (self.dtype == torch.float16)
        if (
            self.pipe is not None
            and self.model_id == model_id
            and self.use_offload == use_offload
            and self.use_vae_fp16_fix == eff_fp16_vae
        ):
            return self.pipe

        if DOWNLOADS.busy(model_id):
            raise ValueError("Este checkpoint está na fila de downloads. Use um modelo disponível enquanto ele baixa.")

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
                    model_id,
                    CACHE_DIR,
                    civitai_token=self.civitai_token,
                    civitai_red_token=self.civitai_red_token,
                )
                if model_id.startswith("http")
                else model_id
            )
            report("Lendo checkpoint e configurando os encoders SDXL")
            pipe = self._load_single_file_with_fallback(ckpt_path)
        elif model_id in ("RunDiffusion/Juggernaut-XL-v9", "SG161222/RealVisXL_V4.0",
                          "cagliostrolab/animagine-xl-3.1") or os.path.isdir(model_id) or cached_checkpoint(model_id):
            storage = CACHE_DIR
            if PERSIST_WEIGHTS and not os.path.isdir(model_id):
                if not os.path.isdir(os.path.dirname(DRIVE_OUTPUT_DIR)):
                    raise RuntimeError("O Drive de pesos não está montado.")
                storage = os.path.join(DRIVE_OUTPUT_DIR, "pesos")
            local = model_id if os.path.isdir(model_id) else prepare_repo(model_id, storage)
            report("Carregando UNet, VAE e encoders do disco")
            pipe = StableDiffusionXLPipeline.from_pretrained(
                local, dtype=self.dtype, local_files_only=True, use_safetensors=True
            )
        else:
            try:
                pipe = StableDiffusionXLPipeline.from_pretrained(
                    model_id,
                    torch_dtype=self.dtype,
                    variant="fp16",
                    use_safetensors=True,
                )
            except (OSError, ValueError):
                pipe = StableDiffusionXLPipeline.from_pretrained(
                    model_id,
                    torch_dtype=self.dtype,
                    use_safetensors=True,
                )

        report("Configurando VAE e memória")
        self._apply_vae_optimizations(pipe, use_vae_fp16_fix=eff_fp16_vae)
        if use_offload:
            pipe.enable_model_cpu_offload()
        else:
            report("Transferindo modelo para " + self.device.upper())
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

    def ensure_lora(self, accel_mode, custom_lora=None, custom_weight=.8, custom_label="", extras=()):
        """Aplica o conjunto completo, preservando adaptadores quando só os pesos mudam."""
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
                    report(f"Carregando {name}")
                    if key == "lightning":
                        self.pipe.load_lora_weights(
                            "ByteDance/SDXL-Lightning", adapter_name=key,
                            weight_name=f"sdxl_lightning_{source[-1]}step_lora.safetensors")
                        continue
                    path = source
                    if source.startswith("http"):
                        path = download_with_curl(source, LORA_CACHE_DIR, self.civitai_token, self.civitai_red_token)
                    if os.path.isfile(path) and path.endswith(".safetensors"):
                        info = inspect_safetensors_file(path)
                        if info["kind"].startswith("checkpoint"):
                            raise ValueError(f"{name} é um checkpoint. Selecione um LoRA.")
                        if not info["compatible_sdxl"] and info["kind"] != "unknown":
                            raise ValueError(f"{name} · {info['summary']}")
                    report(f"Aplicando LoRA · {name}")
                    self.pipe.load_lora_weights(path, adapter_name=key)
                    counts = self._count_active_peft_layers(key)
                    if not counts["total"] and key not in self.pipe.get_active_adapters():
                        raise ValueError(f"{name} não ativou nenhuma camada PEFT.")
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
                ui_log("Baixando ViT-H Image Encoder (h94/IP-Adapter) sob demanda...")
                self.image_encoder = CLIPVisionModelWithProjection.from_pretrained(
                    "h94/IP-Adapter",
                    subfolder="models/image_encoder",
                    torch_dtype=self.dtype,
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
                "h94/IP-Adapter",
                subfolder="sdxl_models",
                weight_name=weight_name,
                image_encoder_folder=None,
            )
            if self.use_offload:
                self.pipe.enable_model_cpu_offload()
            self.ip_adapter_mode = mode

        self.pipe.set_ip_adapter_scale(float(scale))

    def get_img2img_pipe(self):
        sub = AutoPipelineForImage2Image.from_pipe(self.pipe)
        if self.ip_adapter_mode is not None and self.image_encoder is not None:
            sub.register_modules(
                image_encoder=self.image_encoder,
                feature_extractor=self.feature_extractor,
            )
        if self.use_offload:
            sub.enable_model_cpu_offload()
        return sub

    def get_inpaint_pipe(self):
        sub = AutoPipelineForInpainting.from_pipe(self.pipe)
        if self.ip_adapter_mode is not None and self.image_encoder is not None:
            sub.register_modules(
                image_encoder=self.image_encoder,
                feature_extractor=self.feature_extractor,
            )
        if self.use_offload:
            sub.enable_model_cpu_offload()
        return sub


# ---------- Codificador de Prompts Longos (ate 600 tokens / 8 blocos CLIP — compativel com CPU Offload) ----------

def _chunk_ids(tokenizer, text: str, max_chunks: int) -> List[List[int]]:
    bos = tokenizer.bos_token_id
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    ids = tokenizer(text, add_special_tokens=False, truncation=False).input_ids
    max_tokens = max_chunks * 75
    ids = ids[:max_tokens]
    chunks = [ids[i : i + 75] for i in range(0, len(ids), 75)] or [[]]
    while len(chunks) < max_chunks:
        chunks.append([])
    return [[bos] + c + [eos] + [pad] * (75 - len(c)) for c in chunks[:max_chunks]]


def estimate_prompt_tokens(pipe, prompt: str, negative_prompt: str = "") -> Dict[str, int]:
    """Conta tokens reais usando o tokenizer ativo (ou estimativa se nenhum modelo estiver carregado)."""
    p = (prompt or "").strip()
    n = (negative_prompt or "").strip()
    if pipe is not None and hasattr(pipe, "tokenizer") and hasattr(pipe, "tokenizer_2"):
        try:
            pos_tok = max(
                len(pipe.tokenizer(p, add_special_tokens=False, truncation=False).input_ids),
                len(pipe.tokenizer_2(p, add_special_tokens=False, truncation=False).input_ids),
            )
            neg_tok = max(
                len(pipe.tokenizer(n, add_special_tokens=False, truncation=False).input_ids),
                len(pipe.tokenizer_2(n, add_special_tokens=False, truncation=False).input_ids),
            )
            chunks = min(max(math.ceil(max(pos_tok, neg_tok, 1) / 75), 1), MAX_PROMPT_CHUNKS)
            return {"estimated": False, "pos": pos_tok, "neg": neg_tok, "chunks": chunks, "max_tokens": MAX_PROMPT_CHUNKS * 75}
        except Exception:
            pass
    # Estimativa aproximada antes do primeiro load de modelo
    pos_est = int(len(p.replace(",", " , ").split()) * 1.15) if p else 0
    neg_est = int(len(n.replace(",", " , ").split()) * 1.15) if n else 0
    chunks = min(max(math.ceil(max(pos_est, neg_est, 1) / 75), 1), MAX_PROMPT_CHUNKS)
    return {"estimated": True, "pos": pos_est, "neg": neg_est, "chunks": chunks, "max_tokens": MAX_PROMPT_CHUNKS * 75}


def build_prompt_kwargs(pipe, prompt: str, negative_prompt: str, cfg: float) -> Dict:
    """Codifica prompts longos (ate 600 tokens / 8 blocos CLIP) em lote por encoder — com suporte a CPU Offload."""
    prompt = (prompt or "").strip()
    negative_prompt = (negative_prompt or "").strip()

    try:
        n1 = len(pipe.tokenizer(prompt, add_special_tokens=False, truncation=False).input_ids)
        n2 = len(pipe.tokenizer_2(prompt, add_special_tokens=False, truncation=False).input_ids)
        nn1 = len(pipe.tokenizer(negative_prompt, add_special_tokens=False, truncation=False).input_ids)
        nn2 = len(pipe.tokenizer_2(negative_prompt, add_special_tokens=False, truncation=False).input_ids)
        max_tok = max(n1, n2, nn1 if cfg > 1 else 0, nn2 if cfg > 1 else 0, 1)
        max_chunks = min(max(math.ceil(max_tok / 75), 1), MAX_PROMPT_CHUNKS)

        if max_chunks <= 1:
            ui_log(f"Prompt codificado (nativo): {max(n1, n2)} tokens pos / {max(nn1, nn2)} tokens neg (1 bloco CLIP).")
            return {"prompt": prompt, "negative_prompt": negative_prompt}

        # Dispositivo real de execucao (cuda:0 mesmo quando os pesos estao estacionados na CPU via CPU Offload)
        exec_dev = getattr(pipe, "_execution_device", None)
        if exec_dev is None or (isinstance(exec_dev, torch.device) and exec_dev.type == "meta"):
            exec_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif isinstance(exec_dev, str):
            exec_dev = torch.device(exec_dev)

        dtype = pipe.unet.dtype if getattr(pipe, "unet", None) is not None else torch.float16

        pos_c1 = _chunk_ids(pipe.tokenizer, prompt, max_chunks)
        pos_c2 = _chunk_ids(pipe.tokenizer_2, prompt, max_chunks)
        use_neg = float(cfg) > 1.0
        neg_c1 = _chunk_ids(pipe.tokenizer, negative_prompt, max_chunks) if use_neg else None
        neg_c2 = _chunk_ids(pipe.tokenizer_2, negative_prompt, max_chunks) if use_neg else None

        # Passada 1: CLIP-L (text_encoder) em lote unico (evita ping-pong CPU<->GPU no CPU Offload)
        with torch.inference_mode():
            t1_all = torch.tensor(
                pos_c1 + (neg_c1 if use_neg else []), dtype=torch.long, device=exec_dev
            )
            o1 = pipe.text_encoder(t1_all, output_hidden_states=True)
            h1_all = o1.hidden_states[-2].to(device=exec_dev, dtype=dtype)
            h1_pos = h1_all[:max_chunks].reshape(1, max_chunks * 77, -1)
            h1_neg = h1_all[max_chunks:].reshape(1, max_chunks * 77, -1) if use_neg else None

            # Passada 2: CLIP-G (text_encoder_2) em lote unico
            t2_all = torch.tensor(
                pos_c2 + (neg_c2 if use_neg else []), dtype=torch.long, device=exec_dev
            )
            o2 = pipe.text_encoder_2(t2_all, output_hidden_states=True)
            h2_all = o2.hidden_states[-2].to(device=exec_dev, dtype=dtype)
            pooled_all = o2[0].to(device=exec_dev, dtype=dtype)

            h2_pos = h2_all[:max_chunks].reshape(1, max_chunks * 77, -1)
            pos_pool = pooled_all[0:1]
            pos_emb = torch.cat([h1_pos, h2_pos], dim=-1)

            kwargs: Dict[str, Any] = {
                "prompt_embeds": pos_emb,
                "pooled_prompt_embeds": pos_pool,
            }
            if use_neg and h1_neg is not None:
                h2_neg = h2_all[max_chunks:].reshape(1, max_chunks * 77, -1)
                neg_pool = pooled_all[max_chunks : max_chunks + 1]
                kwargs["negative_prompt_embeds"] = torch.cat([h1_neg, h2_neg], dim=-1)
                kwargs["negative_pooled_prompt_embeds"] = neg_pool

        ui_log(
            f"Prompt longo codificado: {max(n1, n2)} tokens pos / {max(nn1, nn2)} tokens neg "
            f"({max_chunks} blocos CLIP, limite {MAX_PROMPT_CHUNKS * 75} tokens)."
        )
        return kwargs

    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Falha ao codificar o prompt. Geração interrompida para evitar corte oculto. {exc}") from exc


# ---------- Utilitarios de Imagem, Mascara, Rosto e Exportacao ----------

def snap64(value: int, minimum: int = 512, maximum: int = 1536) -> int:
    v = max(minimum, min(maximum, int(value)))
    return max(minimum, (v // 64) * 64)


def prepare_sdxl_image(img: Image.Image, max_side: int = 1024) -> Image.Image:
    rgb = img.convert("RGB")
    w, h = rgb.size
    scale = min(max_side / max(w, h), 1.0)
    if max(w, h) < 768:
        scale = 1024 / max(w, h)
    nw = snap64(int(w * scale), minimum=512, maximum=1344)
    nh = snap64(int(h * scale), minimum=512, maximum=1344)
    return rgb.resize((nw, nh), Image.LANCZOS)


def extract_editor_image_and_mask(editor_val) -> Tuple[Optional[Image.Image], Optional[Image.Image]]:
    if editor_val is None:
        return None, None
    if isinstance(editor_val, Image.Image):
        return editor_val.convert("RGB"), None
    if isinstance(editor_val, np.ndarray):
        return Image.fromarray(editor_val).convert("RGB"), None
    if not isinstance(editor_val, dict):
        return None, None

    bg = editor_val.get("background")
    if bg is None:
        bg = editor_val.get("composite")
    if bg is None:
        return None, None

    if isinstance(bg, np.ndarray):
        bg = Image.fromarray(bg)
    bg_rgb = bg.convert("RGB")
    w, h = bg_rgb.size

    layers = editor_val.get("layers") or []
    mask_arr = np.zeros((h, w), dtype=np.uint8)
    for layer in layers:
        if layer is None:
            continue
        layer_img = Image.fromarray(layer) if isinstance(layer, np.ndarray) else layer
        layer_rgba = layer_img.convert("RGBA").resize((w, h), Image.NEAREST)
        alpha = np.array(layer_rgba.split()[-1], dtype=np.uint8)
        mask_arr = np.maximum(mask_arr, np.where(alpha > 10, 255, 0).astype(np.uint8))

    if mask_arr.max() == 0:
        return bg_rgb, None
    return bg_rgb, Image.fromarray(mask_arr, mode="L")


def detect_faces_boxes(pil_img: Image.Image) -> List[Tuple[int, int, int, int]]:
    rgb = np.array(pil_img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    boxes = []
    for xml_name in ("haarcascade_frontalface_alt2.xml", "haarcascade_frontalface_default.xml"):
        xml_path = os.path.join(cv2.data.haarcascades, xml_name)
        if not os.path.exists(xml_path):
            continue
        cascade = cv2.CascadeClassifier(xml_path)
        found = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(36, 36))
        for (x, y, w, h) in found:
            boxes.append((int(x), int(y), int(w), int(h)))
        if boxes:
            break

    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    kept = []
    for box in boxes:
        bx, by, bw, bh = box
        overlap = False
        for kx, ky, kw, kh in kept:
            ix1, iy1 = max(bx, kx), max(by, ky)
            ix2, iy2 = min(bx + bw, kx + kw), min(by + bh, ky + kh)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                if inter / float(min(bw * bh, kw * kh)) > 0.35:
                    overlap = True
                    break
        if not overlap:
            kept.append(box)
    return kept


def auto_crop_reference_face(pil_img: Image.Image) -> Image.Image:
    boxes = detect_faces_boxes(pil_img)
    if not boxes:
        return pil_img.convert("RGB")
    x, y, w, h = boxes[0]
    iw, ih = pil_img.size
    pad = int(max(w, h) * 0.45)
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(iw, x + w + pad)
    y2 = min(ih, y + h + pad)
    return pil_img.convert("RGB").crop((x1, y1, x2, y2))


def create_zone_mask(width: int, height: int, layout: str, zone: str) -> Image.Image:
    mask = np.zeros((height, width), dtype=np.uint8)
    if layout == "left_right":
        if zone == "A":
            mask[:, : int(width * 0.56)] = 255
        else:
            mask[:, int(width * 0.44) :] = 255
    elif layout == "center_bg":
        if zone == "A":
            x1, x2 = int(width * 0.18), int(width * 0.82)
            y1, y2 = int(height * 0.18), int(height * 0.96)
            mask[y1:y2, x1:x2] = 255
        else:
            mask[:, :] = 255
            x1, x2 = int(width * 0.25), int(width * 0.75)
            y1, y2 = int(height * 0.25), int(height * 0.92)
            mask[y1:y2, x1:x2] = 0
    else:
        if zone == "A":
            mask[: int(height * 0.56), :] = 255
        else:
            mask[int(height * 0.44) :, :] = 255

    pil_mask = Image.fromarray(mask, mode="L")
    return pil_mask.filter(ImageFilter.GaussianBlur(radius=max(width, height) // 28))


def composite_masked(
    base_img: Image.Image, edited_img: Image.Image, mask_img: Image.Image, blur_px: int = 10
) -> Image.Image:
    mask_l = mask_img.convert("L").resize(base_img.size, Image.LANCZOS)
    if blur_px > 0:
        mask_l = mask_l.filter(ImageFilter.GaussianBlur(radius=blur_px))
    return Image.composite(edited_img.resize(base_img.size, Image.LANCZOS), base_img, mask_l)


def save_output_image(
    img: Image.Image,
    output_dir: str,
    prefix: str,
    seed: int,
    img_format: str,
    quality: int,
    metadata: Dict,
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    ext = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}.get(img_format.upper(), "png")
    base_name = f"{prefix}_{seed}"
    path = os.path.join(output_dir, f"{base_name}.{ext}")

    save_img = img.convert("RGB") if ext == "jpg" else img
    if ext == "png":
        save_img.save(path, format="PNG")
    elif ext == "jpg":
        save_img.save(path, format="JPEG", quality=int(quality), optimize=True)
    else:
        save_img.save(path, format="WEBP", quality=int(quality))

    meta_path = os.path.join(output_dir, f"{base_name}.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    return path


def create_batch_zip(paths: List[str], output_dir: str) -> Optional[str]:
    valid = [p for p in paths if p and os.path.exists(p)]
    if not valid:
        return None
    zip_path = os.path.join(output_dir, "lote_imagens.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in valid:
            zf.write(p, arcname=os.path.basename(p))
            meta = os.path.splitext(p)[0] + ".json"
            if os.path.exists(meta):
                zf.write(meta, arcname=os.path.basename(meta))
    return zip_path
