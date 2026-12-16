import gc
import json
import logging
import math
import os
import subprocess
import threading
import zipfile
from typing import Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import torch
from PIL import Image, ImageFilter
from diffusers import (
    AutoPipelineForImage2Image,
    AutoPipelineForInpainting,
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
    EulerDiscreteScheduler,
    StableDiffusionXLPipeline,
)
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

# Diretorios e logs estruturados
DEFAULT_OUTPUT_DIR = "/content/studio_outputs"
DRIVE_OUTPUT_DIR = "/content/drive/MyDrive/StudioSDXL_Outputs"
CACHE_DIR = "/content/studio_cache"
LORA_CACHE_DIR = os.path.join(CACHE_DIR, "loras")

os.makedirs(DEFAULT_OUTPUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(LORA_CACHE_DIR, exist_ok=True)

LOG_PATH = os.path.join(DEFAULT_OUTPUT_DIR, "studio.log")
logging.basicConfig(
    filename=LOG_PATH,
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("studio_sdxl")

STOP_EVENT = threading.Event()

# Catalogo de modelos base (sem censura)
MODELS = {
    "juggernaut_v9": "RunDiffusion/Juggernaut-XL-v9",
    "realvis_v4": "SG161222/RealVisXL_V4.0",
    "animagine_31": "cagliostrolab/animagine-xl-3.1",
}
MODEL_CHOICES = [
    ("Juggernaut XL v9 (Fotorrealismo versátil)", "juggernaut_v9"),
    ("RealVisXL v4.0 (Retratos / realismo extremo)", "realvis_v4"),
    ("Animagine XL 3.1 (Anime / Ilustração)", "animagine_31"),
]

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
    ("Quadrado 1:1 (1024x1024)", "sq_1024"),
    ("Retrato 3:4 (896x1152)", "port_896"),
    ("Feed Vertical 4:5 (896x1088)", "feed_896"),
    ("Stories 9:16 (768x1344)", "story_768"),
    ("Paisagem 4:3 (1152x896)", "land_1152"),
    ("Câmera DSLR 3:2 (1216x832)", "dslr_1216"),
    ("Cinema 16:9 (1344x768)", "cine_1344"),
    ("Personalizado (usar sliders abaixo)", "custom"),
]

SAMPLER_CHOICES = [
    ("DPM++ 2M Karras (Qualidade padrão)", "dpmpp_2m_karras"),
    ("DPM++ 2M SDE Karras (Textura / Foto)", "dpmpp_sde_karras"),
    ("Euler a (Criativo / Ilustração)", "euler_a"),
    ("Euler Trailing (Obrigatório p/ Lightning)", "euler_trailing"),
]

ACCEL_CHOICES = [
    ("Desativado (Qualidade máxima)", "none"),
    ("SDXL-Lightning 4 Passos (Turbo ~5s)", "lightning_4"),
    ("SDXL-Lightning 8 Passos (Rápido ~8s)", "lightning_8"),
]

ANATOMY_NEGATIVE_BOOST = (
    "deformed iris, deformed pupils, cross-eyed, asymmetric face, mutated hands, "
    "fused fingers, too many fingers, extra fingers, missing fingers, malformed limbs, "
    "extra arms, extra legs, disfigured body, bad proportions, plastic skin, uncanny valley"
)


def check_cuda() -> Tuple[str, float, torch.dtype]:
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


def _build_safe_cache_filename(url: str, default_ext: str = ".safetensors") -> str:
    parsed = urlparse(url)
    base_part = os.path.basename(parsed.path.rstrip("/")) or "model_file"
    qs = parse_qs(parsed.query)
    file_id = qs.get("fileId", [None])[0]
    if file_id and not base_part.endswith(default_ext):
        base_part = f"{base_part}_file{file_id}"
    safe_base = "".join(c if c.isalnum() or c in ("-", "_", ".") else "_" for c in base_part)
    if not safe_base.endswith(default_ext):
        safe_base += default_ext
    return safe_base


def download_with_curl(
    url: str,
    dest_dir: str,
    civitai_token: str = "",
    default_ext: str = ".safetensors",
) -> str:
    """Baixa checkpoints ou LoRAs em streaming via curl, injetando token Civitai sem hardcode."""
    url_clean = url.strip()
    token = (civitai_token or os.environ.get("CIVITAI_TOKEN", "")).strip()

    if "civitai.com" in url_clean and "token=" not in url_clean and token:
        sep = "&" if "?" in url_clean else "?"
        url_clean = f"{url_clean}{sep}token={token}"

    os.makedirs(dest_dir, exist_ok=True)
    fname = _build_safe_cache_filename(url_clean, default_ext=default_ext)
    local_path = os.path.join(dest_dir, fname)

    if not os.path.exists(local_path):
        logger.info("Baixando arquivo remoto para cache: %s", fname)
        cmd = [
            "curl",
            "-fSL",
            "-A",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
            "-o",
            local_path,
            url_clean,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            if os.path.exists(local_path):
                os.remove(local_path)
            err_msg = res.stderr.strip()
            if "civitai.com" in url_clean and not token:
                raise RuntimeError(
                    f"Falha no download do Civitai ({err_msg}). "
                    "Configure o Secret 'CIVITAI_TOKEN' no Colab ou informe sua API Key na Aba 5."
                )
            raise RuntimeError(f"Falha no download (curl): {err_msg}")

    if os.path.getsize(local_path) < 100_000:
        os.remove(local_path)
        raise ValueError(
            "Arquivo baixado inválido (<100 KB). Verifique se o token do Civitai está correto, "
            "se o modelo exige filtro adulto habilitado na conta ou se está em Acesso Antecipado."
        )
    return local_path


class StudioEngine:
    """Gerencia ciclo de vida de checkpoints, LoRAs, IP-Adapter e sub-pipelines na VRAM."""

    def __init__(self):
        self.gpu_name, self.vram_gb, self.dtype = check_cuda()
        self.pipe: Optional[StableDiffusionXLPipeline] = None
        self.model_id: Optional[str] = None
        self.use_offload: bool = False
        self.active_sampler: Optional[str] = None
        self.active_lora: Optional[str] = None
        self.custom_lora_path: Optional[str] = None
        self.custom_lora_weight: float = 0.8
        self.ip_adapter_mode: Optional[str] = None
        self.image_encoder = None
        self.feature_extractor = None
        self.output_dir = DEFAULT_OUTPUT_DIR
        self.use_drive = False
        self.civitai_token: str = os.environ.get("CIVITAI_TOKEN", "").strip()

    def set_civitai_token(self, token: str) -> str:
        clean = (token or "").strip()
        self.civitai_token = clean
        if clean:
            os.environ["CIVITAI_TOKEN"] = clean
            masked = f"...{clean[-4:]}" if len(clean) >= 4 else "***"
            return f"Token Civitai aplicado nesta sessão ({masked})."
        os.environ.pop("CIVITAI_TOKEN", None)
        return "Token Civitai removido da sessão."

    def _token_status(self) -> str:
        tok = self.civitai_token or os.environ.get("CIVITAI_TOKEN", "").strip()
        if not tok:
            return "Não configurado (opcional — configure em Colab Secrets ou na Aba 5)"
        return f"Configurado (***{tok[-4:]})" if len(tok) >= 4 else "Configurado"

    def get_status_text(self) -> str:
        alloc = torch.cuda.memory_allocated(0) / (1024 ** 3)
        res = torch.cuda.memory_reserved(0) / (1024 ** 3)
        return (
            f"GPU: {self.gpu_name} | Precisão: {str(self.dtype).replace('torch.', '')}\n"
            f"VRAM: {alloc:.2f} GB alocada / {res:.2f} GB reservada (Total: {self.vram_gb:.1f} GB)\n"
            f"Modelo ativo: {self.model_id or 'Nenhum (carrega sob demanda)'}\n"
            f"Acelerador/LoRA: {self.active_lora or 'Nenhum'} | "
            f"IP-Adapter: {self.ip_adapter_mode or 'Descarregado'}\n"
            f"Token Civitai: {self._token_status()}\n"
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
            return f"Salvamento automático no Google Drive ATIVADO: {self.output_dir}"
        self.output_dir = DEFAULT_OUTPUT_DIR
        self.use_drive = False
        return f"Salvamento local restaurado: {self.output_dir}"

    def _apply_vae_optimizations(self, pipe):
        if hasattr(pipe, "vae") and pipe.vae is not None:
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
        self.model_id = None
        self.active_lora = None
        self.active_sampler = None
        self.ip_adapter_mode = None
        gc.collect()
        torch.cuda.empty_cache()
        logger.info("VRAM limpa e modelos descarregados.")
        return "Todos os modelos foram descarregados e a VRAM foi limpa."

    def ensure_base_model(self, model_id: str, use_offload: bool) -> StableDiffusionXLPipeline:
        if (
            self.pipe is not None
            and self.model_id == model_id
            and self.use_offload == use_offload
        ):
            return self.pipe

        if self.pipe is not None:
            del self.pipe
            self.pipe = None
            self.active_lora = None
            self.active_sampler = None
            self.ip_adapter_mode = None
            gc.collect()
            torch.cuda.empty_cache()

        logger.info("Carregando checkpoint base: %s (offload=%s)", model_id, use_offload)
        if model_id.endswith(".safetensors") or model_id.startswith("http"):
            ckpt_path = (
                download_with_curl(model_id, CACHE_DIR, civitai_token=self.civitai_token)
                if model_id.startswith("http")
                else model_id
            )
            pipe = StableDiffusionXLPipeline.from_single_file(
                ckpt_path,
                torch_dtype=self.dtype,
                use_safetensors=True,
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

        self._apply_vae_optimizations(pipe)
        if use_offload:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")

        self.pipe = pipe
        self.model_id = model_id
        self.use_offload = use_offload
        self.active_sampler = None
        self.active_lora = None
        self.ip_adapter_mode = None
        return pipe

    def apply_scheduler(self, sampler_key: str):
        if self.pipe is None:
            return
        if self.active_sampler == sampler_key:
            return
        cfg = self.pipe.scheduler.config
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
                cfg, timestep_spacing="trailing"
            )
        self.active_sampler = sampler_key

    def ensure_lora(
        self,
        accel_mode: str,
        custom_lora: Optional[str] = None,
        custom_weight: float = 0.8,
    ):
        if self.pipe is None:
            return
        target = accel_mode if accel_mode in ("lightning_4", "lightning_8") else "none"
        if custom_lora and custom_lora.strip():
            target = f"custom::{custom_lora.strip()}::{custom_weight:.2f}"

        if self.active_lora == target:
            return

        try:
            self.pipe.unload_lora_weights()
        except Exception:
            pass
        self.active_lora = "none"

        if target == "none":
            return

        if target == "lightning_4":
            logger.info("Baixando/ativando SDXL-Lightning 4-Step LoRA")
            self.pipe.load_lora_weights(
                "ByteDance/SDXL-Lightning",
                weight_name="sdxl_lightning_4step_lora.safetensors",
            )
            self.active_lora = "lightning_4"
        elif target == "lightning_8":
            logger.info("Baixando/ativando SDXL-Lightning 8-Step LoRA")
            self.pipe.load_lora_weights(
                "ByteDance/SDXL-Lightning",
                weight_name="sdxl_lightning_8step_lora.safetensors",
            )
            self.active_lora = "lightning_8"
        elif target.startswith("custom::"):
            source = custom_lora.strip()
            logger.info("Carregando LoRA customizado: %s (peso %.2f)", source, custom_weight)
            if source.startswith("http"):
                local_path = download_with_curl(
                    source, LORA_CACHE_DIR, civitai_token=self.civitai_token
                )
                self.pipe.load_lora_weights(local_path, adapter_name="custom")
            else:
                self.pipe.load_lora_weights(source, adapter_name="custom")
            self.pipe.set_adapters(["custom"], adapter_weights=[float(custom_weight)])
            self.active_lora = target

    def ensure_ip_adapter(self, mode: Optional[str], scale: float = 0.65):
        """mode: None (descarrega), 'face' (Plus-Face ViT-H) ou 'plus' (Objeto/Estilo ViT-H)."""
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
                logger.info("Baixando ViT-H Image Encoder (h94/IP-Adapter) sob demanda...")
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
            logger.info("Carregando IP-Adapter: %s", weight_name)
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


# ---------- Codificador de Prompts Longos (remove limite de 77 tokens do SDXL) ----------

def _chunk_ids(tokenizer, text: str, max_chunks: int) -> List[List[int]]:
    bos = tokenizer.bos_token_id
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    ids = tokenizer(text, add_special_tokens=False).input_ids
    chunks = [ids[i : i + 75] for i in range(0, len(ids), 75)] or [[]]
    while len(chunks) < max_chunks:
        chunks.append([])
    return [[bos] + c + [eos] + [pad] * (75 - len(c)) for c in chunks[:max_chunks]]


def build_prompt_kwargs(pipe, prompt: str, negative_prompt: str, cfg: float) -> Dict:
    """Usa embeddings em blocos quando o prompt passa de 75 tokens; fallback nativo abaixo disso."""
    prompt = (prompt or "").strip()
    negative_prompt = (negative_prompt or "").strip()

    try:
        n1 = len(pipe.tokenizer(prompt, add_special_tokens=False).input_ids)
        n2 = len(pipe.tokenizer_2(prompt, add_special_tokens=False).input_ids)
        nn1 = len(pipe.tokenizer(negative_prompt, add_special_tokens=False).input_ids)
        nn2 = len(pipe.tokenizer_2(negative_prompt, add_special_tokens=False).input_ids)
        max_chunks = max(math.ceil(max(n1, n2, nn1, nn2, 1) / 75), 1)

        if max_chunks <= 1:
            return {"prompt": prompt, "negative_prompt": negative_prompt}

        exec_dev = getattr(pipe, "_execution_device", torch.device("cuda"))
        dtype = pipe.unet.dtype

        def encode_pair(text: str):
            c1 = _chunk_ids(pipe.tokenizer, text, max_chunks)
            c2 = _chunk_ids(pipe.tokenizer_2, text, max_chunks)
            dev1 = next(pipe.text_encoder.parameters()).device
            dev2 = next(pipe.text_encoder_2.parameters()).device

            embeds_list = []
            pooled = None
            with torch.inference_mode():
                for idx in range(max_chunks):
                    t1 = torch.tensor([c1[idx]], dtype=torch.long, device=dev1)
                    t2 = torch.tensor([c2[idx]], dtype=torch.long, device=dev2)
                    o1 = pipe.text_encoder(t1, output_hidden_states=True)
                    o2 = pipe.text_encoder_2(t2, output_hidden_states=True)
                    h1 = o1.hidden_states[-2].to(device=exec_dev, dtype=dtype)
                    h2 = o2.hidden_states[-2].to(device=exec_dev, dtype=dtype)
                    if idx == 0:
                        pooled = o2[0].to(device=exec_dev, dtype=dtype)
                    embeds_list.append(torch.cat([h1, h2], dim=-1))
            return torch.cat(embeds_list, dim=1), pooled

        pos_emb, pos_pool = encode_pair(prompt)
        neg_emb, neg_pool = encode_pair(negative_prompt)
        kwargs = {
            "prompt_embeds": pos_emb,
            "pooled_prompt_embeds": pos_pool,
        }
        if cfg > 1.0:
            kwargs["negative_prompt_embeds"] = neg_emb
            kwargs["negative_pooled_prompt_embeds"] = neg_pool
        return kwargs

    except Exception as exc:
        logger.warning("Fallback para encoder padrão devido a: %s", exc)
        return {"prompt": prompt, "negative_prompt": negative_prompt}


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
    """Extrai imagem base RGB e mascara binaria L a partir do gr.ImageEditor."""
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
        if isinstance(layer, np.ndarray):
            layer_img = Image.fromarray(layer)
        else:
            layer_img = layer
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
    """Cria mascara suave (com gradiente de transicao) para composicao multi-sujeito."""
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
    else:  # top_bottom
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
