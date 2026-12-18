"""Modelos de vídeo expandidos — Registry unificado com suporte completo a todos os modelos da v5.1."""
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class VideoModelFamily(str, Enum):
    WAN = "Wan"
    COGVIDEO = "CogVideoX"
    LTX = "LTX Video"
    HUNYUAN = "HunyuanVideo"
    KREA = "Krea"
    MINIMAX = "MiniMax"
    FLUX = "FLUX"
    QWEN = "Qwen Image"
    ZIMAGE = "Z-Image"


class VideoModality(str, Enum):
    T2V = "t2v"          # Text-to-Video
    I2V = "i2v"          # Image-to-Video
    TI2V = "ti2v"        # Text+Image-to-Video
    CONTROL = "control"  # ControlNet/Video Control


@dataclass
class VideoModelSpec:
    """Especificação completa de um modelo de vídeo (ou keyframe generator)."""
    key: str
    display_name: str
    family: VideoModelFamily
    repo_id: str
    pipeline_class_t2v: Optional[str] = None
    pipeline_class_i2v: Optional[str] = None
    pipeline_class_ti2v: Optional[str] = None
    modalities: List[VideoModality] = field(default_factory=lambda: [VideoModality.T2V, VideoModality.I2V])
    default_resolution: Tuple[int, int] = (832, 480)
    default_fps: int = 24
    max_frames: int = 241
    vram_gb_min: int = 16
    vram_gb_recommended: int = 24
    supports_lora: bool = True
    supports_controlnet: bool = False
    scheduler_class: Optional[str] = None
    scheduler_config: Dict[str, Any] = field(default_factory=dict)
    vae_class: Optional[str] = None
    vae_subfolder: str = "vae"
    vae_dtype: str = "float32"
    expand_timesteps: bool = False
    transformers_version_min: str = "4.40.0"
    diffusers_version_min: str = "0.43.0"
    notes: str = ""
    experimental: bool = False
    license: str = "Apache-2.0"
    tags: List[str] = field(default_factory=list)


# ============================================================
# REGISTRY COMPLETO DE MODELOS (18 Modelos da v5.1)
# ============================================================

VIDEO_MODELS: Dict[str, VideoModelSpec] = {
    # --- WAN 2.2 (Oficial Wan-AI) ---
    "wan22_ti2v_5b": VideoModelSpec(
        key="wan22_ti2v_5b",
        display_name="Wan 2.2 · TI2V · 5B",
        family=VideoModelFamily.WAN,
        repo_id="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        pipeline_class_t2v="WanPipeline",
        pipeline_class_i2v="WanImageToVideoPipeline",
        pipeline_class_ti2v="WanImageToVideoPipeline",
        modalities=[VideoModality.T2V, VideoModality.I2V, VideoModality.TI2V],
        default_resolution=(832, 480),
        default_fps=24,
        max_frames=241,
        vram_gb_min=16,
        vram_gb_recommended=24,
        supports_lora=True,
        scheduler_class="UniPCMultistepScheduler",
        scheduler_config={"flow_shift": 5.0},
        vae_class="AutoencoderKLWan",
        vae_dtype="float32",
        expand_timesteps=True,
        notes="Modelo base equilibrado. Suporta texto, imagem e texto+imagem. Melhor custo/benefício.",
        tags=["official", "versatile", "camera-control", "production-ready"],
    ),
    "wan22_t2v_14b": VideoModelSpec(
        key="wan22_t2v_14b",
        display_name="Wan 2.2 · T2V · 14B",
        family=VideoModelFamily.WAN,
        repo_id="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        pipeline_class_t2v="WanPipeline",
        pipeline_class_i2v=None,
        modalities=[VideoModality.T2V],
        default_resolution=(1280, 704),
        default_fps=24,
        max_frames=241,
        vram_gb_min=32,
        vram_gb_recommended=48,
        supports_lora=True,
        scheduler_class="UniPCMultistepScheduler",
        scheduler_config={"flow_shift": 5.0},
        vae_class="AutoencoderKLWan",
        vae_dtype="float32",
        expand_timesteps=False,
        notes="Apenas texto-para-vídeo. Qualidade superior, requer A100 40GB+ ou offload + 8-bit.",
        experimental=True,
        tags=["official", "high-quality", "t2v-only"],
    ),
    "wan22_i2v_14b": VideoModelSpec(
        key="wan22_i2v_14b",
        display_name="Wan 2.2 · I2V · 14B",
        family=VideoModelFamily.WAN,
        repo_id="Wan-AI/Wan2.2-I2V-A14B-Diffusers",
        pipeline_class_t2v=None,
        pipeline_class_i2v="WanImageToVideoPipeline",
        modalities=[VideoModality.I2V],
        default_resolution=(1280, 704),
        default_fps=24,
        max_frames=241,
        vram_gb_min=32,
        vram_gb_recommended=48,
        supports_lora=True,
        scheduler_class="UniPCMultistepScheduler",
        scheduler_config={"flow_shift": 5.0},
        vae_class="AutoencoderKLWan",
        vae_dtype="float32",
        expand_timesteps=False,
        notes="Apenas imagem-para-vídeo. Qualidade superior, requer A100 40GB+ ou offload + 8-bit.",
        experimental=True,
        tags=["official", "high-quality", "i2v-only"],
    ),
    "wan21_t2v_14b": VideoModelSpec(
        key="wan21_t2v_14b",
        display_name="Wan 2.1 · T2V · 14B",
        family=VideoModelFamily.WAN,
        repo_id="Wan-AI/Wan2.1-T2V-14B-Diffusers",
        pipeline_class_t2v="WanPipeline",
        modalities=[VideoModality.T2V],
        default_resolution=(1280, 704),
        default_fps=24,
        max_frames=241,
        vram_gb_min=32,
        vram_gb_recommended=48,
        supports_lora=True,
        vae_class="AutoencoderKLWan",
        vae_dtype="float32",
        experimental=True,
        notes="Versão anterior do Wan. Útil para compatibilidade com LoRAs treinadas em 2.1.",
        tags=["legacy", "compatibility"],
    ),
    "wan21_i2v_14b": VideoModelSpec(
        key="wan21_i2v_14b",
        display_name="Wan 2.1 · I2V · 14B",
        family=VideoModelFamily.WAN,
        repo_id="Wan-AI/Wan2.1-I2V-14B-Diffusers",
        pipeline_class_i2v="WanImageToVideoPipeline",
        modalities=[VideoModality.I2V],
        default_resolution=(1280, 704),
        default_fps=24,
        max_frames=241,
        vram_gb_min=32,
        vram_gb_recommended=48,
        supports_lora=True,
        vae_class="AutoencoderKLWan",
        vae_dtype="float32",
        experimental=True,
        tags=["legacy", "compatibility"],
    ),

    # --- COGVIDEOX (THUDM/ZAI) ---
    "cogvideox_2b": VideoModelSpec(
        key="cogvideox_2b",
        display_name="CogVideoX · 2B",
        family=VideoModelFamily.COGVIDEO,
        repo_id="zai-org/CogVideoX-2b",
        pipeline_class_t2v="CogVideoXPipeline",
        modalities=[VideoModality.T2V],
        default_resolution=(720, 480),
        default_fps=8,
        max_frames=49,
        vram_gb_min=12,
        vram_gb_recommended=16,
        supports_lora=True,
        scheduler_class="CogVideoXDPMScheduler",
        notes="Modelo leve, rápido. Apenas T2V. Resolução fixa 720x480, 8fps. Ideal para prévias.",
        tags=["fast", "lightweight", "t2v-only", "preview"],
    ),
    "cogvideox_5b": VideoModelSpec(
        key="cogvideox_5b",
        display_name="CogVideoX · 5B",
        family=VideoModelFamily.COGVIDEO,
        repo_id="zai-org/CogVideoX-5b",
        pipeline_class_t2v="CogVideoXPipeline",
        modalities=[VideoModality.T2V],
        default_resolution=(720, 480),
        default_fps=8,
        max_frames=49,
        vram_gb_min=16,
        vram_gb_recommended=24,
        supports_lora=True,
        scheduler_class="CogVideoXDPMScheduler",
        notes="Versão 5B, melhor qualidade. Apenas T2V. Resolução fixa 720x480, 8fps.",
        tags=["balanced", "t2v-only"],
    ),
    "cogvideox_5b_i2v": VideoModelSpec(
        key="cogvideox_5b_i2v",
        display_name="CogVideoX · 5B · I2V",
        family=VideoModelFamily.COGVIDEO,
        repo_id="zai-org/CogVideoX-5b-I2V",
        pipeline_class_i2v="CogVideoXImageToVideoPipeline",
        modalities=[VideoModality.I2V],
        default_resolution=(720, 480),
        default_fps=8,
        max_frames=49,
        vram_gb_min=16,
        vram_gb_recommended=24,
        supports_lora=True,
        scheduler_class="CogVideoXDPMScheduler",
        notes="Versão I2V do CogVideoX 5B. Resolução fixa 720x480, 8fps.",
        tags=["i2v-only"],
    ),

    # --- LTX VIDEO (Lightricks) ---
    "ltx_video_095": VideoModelSpec(
        key="ltx_video_095",
        display_name="LTX Video · 0.9.5",
        family=VideoModelFamily.LTX,
        repo_id="Lightricks/LTX-Video-0.9.5",
        pipeline_class_t2v="LTXPipeline",
        pipeline_class_i2v="LTXConditionPipeline",
        modalities=[VideoModality.T2V, VideoModality.I2V, VideoModality.CONTROL],
        default_resolution=(768, 512),
        default_fps=24,
        max_frames=241,
        vram_gb_min=12,
        vram_gb_recommended=16,
        supports_lora=True,
        supports_controlnet=True,
        scheduler_class="FlowMatchEulerDiscreteScheduler",
        notes="Mais rápido (DiT + condicionamento de frame inicial/final). Suporta keyframe conditioning nativo.",
        tags=["fastest", "keyframe-conditioning", "controlnet"],
    ),
    "ltx_video_2": VideoModelSpec(
        key="ltx_video_2",
        display_name="LTX Video · 2.0",
        family=VideoModelFamily.LTX,
        repo_id="Lightricks/LTX-Video",
        pipeline_class_t2v="LTXPipeline",
        pipeline_class_i2v="LTXConditionPipeline",
        modalities=[VideoModality.T2V, VideoModality.I2V, VideoModality.CONTROL],
        default_resolution=(768, 512),
        default_fps=24,
        max_frames=241,
        vram_gb_min=12,
        vram_gb_recommended=24,
        supports_lora=True,
        supports_controlnet=True,
        scheduler_class="FlowMatchEulerDiscreteScheduler",
        experimental=True,
        notes="LTX Video latest - versão mais recente com qualidade melhorada. Experimental.",
        tags=["fastest", "keyframe-conditioning", "experimental"],
    ),

    # --- HUNYUAN VIDEO (Tencent) ---
    "hunyuan_video": VideoModelSpec(
        key="hunyuan_video",
        display_name="HunyuanVideo",
        family=VideoModelFamily.HUNYUAN,
        repo_id="hunyuanvideo-community/HunyuanVideo",
        pipeline_class_t2v="HunyuanVideoPipeline",
        modalities=[VideoModality.T2V],
        default_resolution=(1280, 720),
        default_fps=24,
        max_frames=241,
        vram_gb_min=48,
        vram_gb_recommended=80,
        supports_lora=True,
        scheduler_class="FlowMatchEulerDiscreteScheduler",
        experimental=True,
        notes="SOTA open-source quality. Muito pesado - requer A100 40/80GB ou H100. Apenas T2V.",
        tags=["sota", "high-quality", "t2v-only", "heavy"],
    ),

    # --- KREA 2 (Krea AI) ---
    "krea_2": VideoModelSpec(
        key="krea_2",
        display_name="Krea 2",
        family=VideoModelFamily.KREA,
        repo_id="krea-ai/Krea-2-Video",
        pipeline_class_t2v="DiffusionPipeline",
        pipeline_class_i2v="DiffusionPipeline",
        modalities=[VideoModality.T2V, VideoModality.I2V],
        default_resolution=(1024, 576),
        default_fps=24,
        max_frames=161,
        vram_gb_min=24,
        vram_gb_recommended=40,
        supports_lora=True,
        experimental=True,
        notes="Krea 2 (experimental) - carregado via DiffusionPipeline quando disponível no Hub.",
        tags=["commercial", "motion-control", "experimental"],
    ),

    # --- MINIMAX H3 (MiniMax) ---
    "minimax_h3": VideoModelSpec(
        key="minimax_h3",
        display_name="MiniMax H3",
        family=VideoModelFamily.MINIMAX,
        repo_id="MiniMax/MiniMax-H3-Video",
        pipeline_class_t2v="DiffusionPipeline",
        pipeline_class_i2v="DiffusionPipeline",
        modalities=[VideoModality.T2V, VideoModality.I2V],
        default_resolution=(1280, 720),
        default_fps=24,
        max_frames=241,
        vram_gb_min=24,
        vram_gb_recommended=40,
        supports_lora=True,
        experimental=True,
        notes="MiniMax H3 (experimental) - carregado via DiffusionPipeline quando disponível no Hub.",
        tags=["recent", "high-quality", "experimental"],
    ),

    # --- FLUX (Black Forest Labs — Keyframe / Init Frame Generators) ---
    "flux_1_schnell": VideoModelSpec(
        key="flux_1_schnell",
        display_name="FLUX.1 Schnell (Keyframe)",
        family=VideoModelFamily.FLUX,
        repo_id="black-forest-labs/FLUX.1-schnell",
        pipeline_class_t2v="FluxPipeline",
        modalities=[VideoModality.T2V],
        default_resolution=(1024, 1024),
        default_fps=24,
        max_frames=1,
        vram_gb_min=16,
        vram_gb_recommended=24,
        supports_lora=True,
        experimental=True,
        notes="FLUX.1 Schnell - modelo de IMAGEM (gera keyframe estático de alta qualidade em MP4/PNG).",
        tags=["image-model", "keyframe-generation", "high-quality"],
    ),
    "flux_1_dev": VideoModelSpec(
        key="flux_1_dev",
        display_name="FLUX.1 Dev (Keyframe)",
        family=VideoModelFamily.FLUX,
        repo_id="black-forest-labs/FLUX.1-dev",
        pipeline_class_t2v="FluxPipeline",
        modalities=[VideoModality.T2V],
        default_resolution=(1024, 1024),
        default_fps=24,
        max_frames=1,
        vram_gb_min=24,
        vram_gb_recommended=40,
        supports_lora=True,
        experimental=True,
        notes="FLUX.1 Dev - modelo de IMAGEM de maior qualidade (requer acesso aprovado no HF).",
        tags=["image-model", "keyframe-generation", "premium"],
    ),
    "flux_2": VideoModelSpec(
        key="flux_2",
        display_name="FLUX.2 (Keyframe)",
        family=VideoModelFamily.FLUX,
        repo_id="black-forest-labs/FLUX.2",
        pipeline_class_t2v="FluxPipeline",
        modalities=[VideoModality.T2V],
        default_resolution=(1024, 1024),
        default_fps=24,
        max_frames=1,
        vram_gb_min=24,
        vram_gb_recommended=40,
        supports_lora=True,
        experimental=True,
        notes="FLUX.2 (experimental) - modelo de IMAGEM para keyframes.",
        tags=["image-model", "future", "keyframe-generation"],
    ),

    # --- QWEN IMAGE (Alibaba) ---
    "qwen_image": VideoModelSpec(
        key="qwen_image",
        display_name="Qwen Image (Keyframe)",
        family=VideoModelFamily.QWEN,
        repo_id="Qwen/Qwen-Image",
        pipeline_class_t2v="QwenImagePipeline",
        modalities=[VideoModality.T2V],
        default_resolution=(1024, 1024),
        default_fps=24,
        max_frames=1,
        vram_gb_min=16,
        vram_gb_recommended=24,
        supports_lora=True,
        experimental=True,
        notes="Qwen Image - modelo de IMAGEM multilíngue (PT/EN/ZH) para keyframes.",
        tags=["image-model", "multilingual", "portuguese-native", "keyframe-generation"],
    ),

    # --- Z-IMAGE TURBO (Z-AI) ---
    "zimage_turbo": VideoModelSpec(
        key="zimage_turbo",
        display_name="Z-Image Turbo (Keyframe)",
        family=VideoModelFamily.ZIMAGE,
        repo_id="Tongyi-MAI/Z-Image-Turbo",
        pipeline_class_t2v="ZImagePipeline",
        modalities=[VideoModality.T2V],
        default_resolution=(1024, 1024),
        default_fps=24,
        max_frames=1,
        vram_gb_min=12,
        vram_gb_recommended=16,
        supports_lora=True,
        experimental=True,
        notes="Z-Image Turbo - modelo de IMAGEM ultra-rápido para keyframes.",
        tags=["image-model", "turbo", "fastest", "keyframe-generation"],
    ),
}

# Aliases legados da v4.0 para retrocompatibilidade com JSONs e testes
LEGACY_MODEL_ALIASES: Dict[str, str] = {
    "Wan 2.2 · 5B": "wan22_ti2v_5b",
    "Wan 2.2 · TI2V · 5B": "wan22_ti2v_5b",
    "Wan 2.2 · A14B": "wan22_t2v_14b",
    "CogVideoX · 2B": "cogvideox_2b",
    "CogVideoX · 5B": "cogvideox_5b",
    "CogVideoX · 5B · I2V": "cogvideox_5b_i2v",
    "LTX Video · 0.9.5": "ltx_video_095",
    "LTX Video · 2.0": "ltx_video_2",
    "HunyuanVideo": "hunyuan_video",
}


# ============================================================
# PERFIS DE QUALIDADE POR FAMÍLIA
# ============================================================

QUALITY_PROFILES: Dict[str, Dict[str, Any]] = {
    "preview_1s": {
        "label": "Prévia · 1s",
        "description": "Teste rápido de composição e movimento",
        "seconds": 1,
        "frames": 25,
        "steps": {
            VideoModelFamily.WAN: 12,
            VideoModelFamily.COGVIDEO: 8,
            VideoModelFamily.LTX: 6,
            VideoModelFamily.HUNYUAN: 12,
            VideoModelFamily.KREA: 10,
            VideoModelFamily.MINIMAX: 10,
            VideoModelFamily.FLUX: 4,
            VideoModelFamily.QWEN: 8,
            VideoModelFamily.ZIMAGE: 4,
        },
        "resolution_scale": 0.5,
    },
    "fast_2s": {
        "label": "Rápido · 2s",
        "description": "Iteração rápida com qualidade aceitável",
        "seconds": 2,
        "frames": 49,
        "steps": {
            VideoModelFamily.WAN: 18,
            VideoModelFamily.COGVIDEO: 12,
            VideoModelFamily.LTX: 10,
            VideoModelFamily.HUNYUAN: 18,
            VideoModelFamily.KREA: 15,
            VideoModelFamily.MINIMAX: 15,
            VideoModelFamily.FLUX: 4,
            VideoModelFamily.QWEN: 14,
            VideoModelFamily.ZIMAGE: 4,
        },
        "resolution_scale": 0.75,
    },
    "standard_5s": {
        "label": "Padrão · 5s",
        "description": "Qualidade balanceada para uso geral",
        "seconds": 5,
        "frames": 121,
        "steps": {
            VideoModelFamily.WAN: 30,
            VideoModelFamily.COGVIDEO: 20,
            VideoModelFamily.LTX: 20,
            VideoModelFamily.HUNYUAN: 28,
            VideoModelFamily.KREA: 25,
            VideoModelFamily.MINIMAX: 25,
            VideoModelFamily.FLUX: 12,
            VideoModelFamily.QWEN: 20,
            VideoModelFamily.ZIMAGE: 8,
        },
        "resolution_scale": 1.0,
    },
    "hd_5s": {
        "label": "HD · 5s",
        "description": "Alta resolução para produção",
        "seconds": 5,
        "frames": 121,
        "steps": {
            VideoModelFamily.WAN: 40,
            VideoModelFamily.COGVIDEO: 28,
            VideoModelFamily.LTX: 30,
            VideoModelFamily.HUNYUAN: 35,
            VideoModelFamily.KREA: 30,
            VideoModelFamily.MINIMAX: 30,
            VideoModelFamily.FLUX: 20,
            VideoModelFamily.QWEN: 28,
            VideoModelFamily.ZIMAGE: 9,
        },
        "resolution_scale": 1.5,
    },
    "long_10s": {
        "label": "Longa · 10s",
        "description": "Duração estendida (experimental >5s)",
        "seconds": 10,
        "frames": 241,
        "steps": {
            VideoModelFamily.WAN: 50,
            VideoModelFamily.COGVIDEO: 35,
            VideoModelFamily.LTX: 30,
            VideoModelFamily.HUNYUAN: 45,
            VideoModelFamily.KREA: 40,
            VideoModelFamily.MINIMAX: 40,
            VideoModelFamily.FLUX: 20,
            VideoModelFamily.QWEN: 28,
            VideoModelFamily.ZIMAGE: 9,
        },
        "resolution_scale": 1.0,
    },
}

LEGACY_PROFILE_ALIASES: Dict[str, str] = {
    "Prévia · 1 s": "preview_1s",
    "Prévia · 1s": "preview_1s",
    "Curto · 2 s": "fast_2s",
    "Rápido · 2s": "fast_2s",
    "Teste · 5 s": "standard_5s",
    "Padrão · 5s": "standard_5s",
    "HD · 5 s": "hd_5s",
    "HD · 5s": "hd_5s",
    "Longa · 10s": "long_10s",
}


# ============================================================
# CAMERA, NEGATIVE, STYLE, LIGHTING & ENVIRONMENT PRESETS
# ============================================================

CAMERA_PRESETS: Dict[str, str] = {
    "free": "",
    "locked": "Locked tripod, fixed focal length, steady framing throughout.",
    "full_body": (
        "Wide full-body tracking shot. Camera retreats at walking speed. "
        "Keep constant subject size and visible pavement below both shoes throughout."
    ),
    "orbit": (
        "Wide lateral arc around subject at constant distance, fixed focal length. "
        "Maintain generous margins and constant subject size throughout."
    ),
    "push_in": "Slow smooth camera push in toward main subject.",
    "lateral_track": "Steady lateral tracking shot with natural parallax and constant framing.",
    "dolly_out": "Smooth slow dolly out, gradually revealing more surroundings.",
    "aerial": "Aerial drone shot, smooth descent, wide establishing view.",
    "macro": "Extreme close-up, shallow depth of field, slow focus pull.",
    "handheld": "Subtle handheld camera movement, natural micro-shake, documentary style.",
    "crane_up": "Crane shot rising smoothly, revealing environment from above.",
    "crane_down": "Crane shot descending smoothly, approaching subject from above.",
    "zoom_in": "Slow optical zoom in, maintaining focus on subject.",
    "zoom_out": "Slow optical zoom out, revealing context.",
    "dutch_angle": "Tilted camera angle (15-30 degrees), dynamic tension.",
    "snappy": "Quick snappy camera moves, energetic pacing, music video style.",
}

LEGACY_CAMERA_ALIASES: Dict[str, str] = {
    "Livre": "free",
    "Tripé fixo": "locked",
    "Corpo inteiro": "full_body",
    "Órbita": "orbit",
    "Aproximação": "push_in",
    "Tracking lateral": "lateral_track",
    "Recuo": "dolly_out",
    "Aérea / Drone": "aerial",
    "Macro": "macro",
}

NEGATIVE_PRESETS: Dict[str, str] = {
    "basic": "blurry, static, distorted, flicker, watermark, subtitles, jitter, shaking",
    "portrait": "blurry face, distorted eyes, facial morphing, flicker, abrupt head turns, identity change, asymmetric face, bad anatomy",
    "walking": "cropped feet, cropped head, sliding feet, stiff arms, extra limbs, unnatural gait, floating, moonwalk",
    "vehicle": "warped bodywork, rotating wheels artifacts, sudden acceleration, motion blur, distorted wheels, melting car",
    "detailed": "low quality, deformed anatomy, morphing, warping, melting, inconsistent geometry, flickering, duplicated objects, unnatural physics, frozen motion, oversaturated, compression artifacts, bad composition",
    "anime": "3d render, photorealistic, realistic, photo, live action, bad lineart, broken lines, messy sketch",
    "cinematic": "amateur, handheld shake, auto-focus hunting, overexposed, underexposed, color cast, noise, grain, vignetting",
}

LEGACY_NEGATIVE_ALIASES: Dict[str, str] = {
    "Básico": "basic",
    "Retrato": "portrait",
    "Caminhada": "walking",
    "Veículo": "vehicle",
    "Detalhado": "detailed",
    "Anime": "anime",
    "Cinemático": "cinematic",
}

VIDEO_STYLE_PRESETS: Dict[str, str] = {
    "Livre (sem estilo extra)": "",
    "Cinematográfico": "cinematic, filmic, movie still, professional cinematography",
    "Fotorrealista": "photorealistic, hyperrealistic, raw photo, 8k uhd, dslr",
    "Anime": "anime style, cel shaded, key animation, studio ghibli style",
    "Anime Detalhado": "detailed anime, intricate linework, vibrant colors, makoto shinkai style",
    "Ilustração": "digital illustration, artstation, concept art, detailed",
    "Pintura a Óleo": "oil painting, impasto, brush strokes, classical",
    "Aquarela": "watercolor, wet on wet, soft edges, flowing",
    "Cyberpunk": "cyberpunk, neon lights, high tech low life, blade runner aesthetic",
    "Steampunk": "steampunk, brass gears, victorian, mechanical",
    "Fantasia Épica": "epic fantasy, magical, ethereal, dramatic lighting",
    "Terror": "horror, dark atmosphere, ominous, unsettling, volumetric fog",
    "Documentário": "documentary style, natural lighting, candid, authentic",
    "Vintage": "vintage, film grain, analog photography, nostalgic",
    "Minimalista": "minimalist, clean composition, negative space, simple",
    "Abstrato": "abstract, non-representational, colors, shapes, forms",
}

VIDEO_LIGHTING_PRESETS: Dict[str, str] = {
    "Livre": "",
    "Natural": "natural lighting, sunlight, soft shadows",
    "Golden Hour": "golden hour, warm light, long shadows, backlit",
    "Blue Hour": "blue hour, twilight, cool tones, city lights",
    "Estúdio": "studio lighting, softbox, key light, fill light, rim light",
    "Volumétrica": "volumetric lighting, god rays, light shafts, atmospheric",
    "Neon": "neon lighting, colorful lights, cyberpunk, glow",
    "Chiaroscuro": "chiaroscuro, dramatic contrast, strong shadows",
    "Silhueta": "silhouette, backlit, rim light, dark foreground",
    "Noturno": "night, moonlight, starry sky, low key",
    "Overcast": "overcast, diffused light, soft shadows, muted",
    "Hard Light": "hard light, sharp shadows, high contrast, direct sun",
}

VIDEO_ENVIRONMENT_PRESETS: Dict[str, str] = {
    "Livre": "",
    "Floresta": "dense forest, ancient trees, moss, dappled light",
    "Jungla": "tropical jungle, vines, exotic plants, humidity",
    "Montanhas": "mountains, peaks, valleys, alpine, majestic",
    "Deserto": "desert, sand dunes, heat haze, vast expanse",
    "Praia": "beach, ocean waves, golden sand, horizon",
    "Cidade": "urban city, buildings, streets, metropolitan",
    "Cyberpunk": "cyberpunk city, neon, rain, holograms, towering",
    "Espaço": "space, stars, galaxies, nebulae, planets",
    "Subaquático": "underwater, coral reef, marine life, caustics",
    "Ruínas": "ancient ruins, crumbling stone, overgrown, mysterious",
    "Castelo": "castle, medieval, fortress, stone walls, towers",
    "Laboratório": "laboratory, scientific equipment, sterile, futuristic",
    "Nave Espacial": "spaceship interior, sci-fi, corridors, panels",
    "Pós-Apocalíptico": "post-apocalyptic, ruins, abandoned, decay",
    "Fantasia": "fantasy realm, magical, floating islands, ethereal",
}


# ============================================================
# HELPERS & RESOLVERS
# ============================================================

def resolve_model_key(key_or_name: str) -> str:
    if key_or_name in VIDEO_MODELS:
        return key_or_name
    if key_or_name in LEGACY_MODEL_ALIASES:
        return LEGACY_MODEL_ALIASES[key_or_name]
    for k, spec in VIDEO_MODELS.items():
        if spec.display_name == key_or_name:
            return k
    return key_or_name


def get_model_spec(key: str) -> Optional[VideoModelSpec]:
    return VIDEO_MODELS.get(resolve_model_key(key))


def resolve_profile_key(profile_key_or_label: str) -> str:
    if profile_key_or_label in QUALITY_PROFILES:
        return profile_key_or_label
    if profile_key_or_label in LEGACY_PROFILE_ALIASES:
        return LEGACY_PROFILE_ALIASES[profile_key_or_label]
    for k, data in QUALITY_PROFILES.items():
        if data.get("label") == profile_key_or_label:
            return k
    return "standard_5s"


def resolve_camera_key(camera_key_or_label: str) -> str:
    if camera_key_or_label in CAMERA_PRESETS:
        return camera_key_or_label
    return LEGACY_CAMERA_ALIASES.get(camera_key_or_label, "free")


def resolve_negative_key(neg_key_or_label: str) -> str:
    if neg_key_or_label in NEGATIVE_PRESETS:
        return neg_key_or_label
    return LEGACY_NEGATIVE_ALIASES.get(neg_key_or_label, neg_key_or_label)


def get_models_by_family(family: VideoModelFamily) -> List[VideoModelSpec]:
    return [m for m in VIDEO_MODELS.values() if m.family == family]


def get_models_by_modality(modality: VideoModality) -> List[VideoModelSpec]:
    return [m for m in VIDEO_MODELS.values() if modality in m.modalities]


def get_model_choices() -> List[Tuple[str, str]]:
    """Retorna lista de (display_name, key) para dropdown Gradio."""
    return [(spec.display_name, key) for key, spec in VIDEO_MODELS.items()]


def get_model_choices_filtered(
    modality: Optional[VideoModality] = None,
    family: Optional[VideoModelFamily] = None,
    exclude_experimental: bool = False,
    min_vram_gb: int = 0,
) -> List[Tuple[str, str]]:
    models = list(VIDEO_MODELS.values())
    if modality:
        models = [m for m in models if modality in m.modalities]
    if family:
        models = [m for m in models if m.family == family]
    if exclude_experimental:
        models = [m for m in models if not m.experimental]
    if min_vram_gb:
        models = [m for m in models if m.vram_gb_min >= min_vram_gb]
    allowed = {m.key for m in models}
    return [(m.display_name, k) for k, m in VIDEO_MODELS.items() if k in allowed]


def get_profile_steps(profile_key: str, family: VideoModelFamily) -> int:
    key = resolve_profile_key(profile_key)
    profile = QUALITY_PROFILES.get(key, QUALITY_PROFILES["standard_5s"])
    steps_map = profile["steps"]
    if family in steps_map:
        return steps_map[family]
    if family.value in steps_map:
        return steps_map[family.value]
    return 30


def get_profile_frames(profile_key: str) -> int:
    key = resolve_profile_key(profile_key)
    profile = QUALITY_PROFILES.get(key, QUALITY_PROFILES["standard_5s"])
    return int(profile["frames"])


def get_profile_seconds(profile_key: str) -> int:
    key = resolve_profile_key(profile_key)
    profile = QUALITY_PROFILES.get(key, QUALITY_PROFILES["standard_5s"])
    if "seconds" in profile:
        return int(profile["seconds"])
    return max(1, (int(profile["frames"]) - 1) // 24)


def get_profile_resolution_scale(profile_key: str) -> float:
    key = resolve_profile_key(profile_key)
    profile = QUALITY_PROFILES.get(key, QUALITY_PROFILES["standard_5s"])
    return float(profile["resolution_scale"])


def compose_camera_prompt(user_prompt: str, camera_key: str) -> str:
    cam = CAMERA_PRESETS.get(resolve_camera_key(camera_key), "")
    return f"{cam} {user_prompt}".strip() if cam else user_prompt


def get_negative_prompt(preset_key: str, custom: str = "") -> str:
    resolved = resolve_negative_key(preset_key)
    base = NEGATIVE_PRESETS.get(resolved, NEGATIVE_PRESETS["basic"])
    if custom:
        return f"{base}, {custom}" if base else custom
    return base


# ============================================================
# LORA COMPATIBILITY SPECS
# ============================================================

@dataclass
class LoRACompatSpec:
    model_key: str
    base_model_hint: str
    trigger_words: List[str] = field(default_factory=list)
    compatible_families: List[VideoModelFamily] = field(default_factory=list)
    compatible_modalities: List[VideoModality] = field(default_factory=list)
    weight_range: Tuple[float, float] = (0.1, 1.5)
    notes: str = ""


LORA_COMPAT_DB: Dict[str, LoRACompatSpec] = {
    "wan22_cinematic_light": LoRACompatSpec(
        model_key="wan22_ti2v_5b",
        base_model_hint="Wan2.2-TI2V-5B",
        trigger_words=["cinematic lighting", "volumetric", "rim light"],
        compatible_families=[VideoModelFamily.WAN],
        compatible_modalities=[VideoModality.T2V, VideoModality.I2V, VideoModality.TI2V],
    ),
    "wan22_motion_blur": LoRACompatSpec(
        model_key="wan22_ti2v_5b",
        base_model_hint="Wan2.2-TI2V-5B",
        trigger_words=["motion blur", "dynamic motion"],
        compatible_families=[VideoModelFamily.WAN],
        compatible_modalities=[VideoModality.T2V, VideoModality.I2V],
    ),
    "cogvideox_style_anime": LoRACompatSpec(
        model_key="cogvideox_5b",
        base_model_hint="CogVideoX-5b",
        trigger_words=["anime style", "cel shaded"],
        compatible_families=[VideoModelFamily.COGVIDEO],
        compatible_modalities=[VideoModality.T2V],
    ),
    "ltx_style_realistic": LoRACompatSpec(
        model_key="ltx_video_095",
        base_model_hint="LTX-Video-0.9.5",
        trigger_words=["photorealistic", "cinematic"],
        compatible_families=[VideoModelFamily.LTX],
        compatible_modalities=[VideoModality.T2V, VideoModality.I2V],
    ),
}


def validate_lora_compatibility(
    lora_metadata: Dict[str, Any],
    target_model_key: str,
) -> Tuple[bool, str]:
    """Valida se um LoRA é compatível com o modelo alvo."""
    target_spec = get_model_spec(target_model_key)
    if not target_spec:
        return False, f"Modelo alvo '{target_model_key}' não encontrado no registry."

    lora_family = (lora_metadata.get("family") or "").lower()
    target_family = target_spec.family.value.lower()

    if lora_family and lora_family not in ("não identificada", "nao identificada", "unknown"):
        if target_family not in lora_family and lora_family not in target_family:
            base_hint = (lora_metadata.get("base_model_hint") or "").lower()
            if (
                base_hint
                and target_spec.key not in base_hint
                and target_family not in base_hint
                and target_spec.repo_id.split("/")[-1].lower() not in base_hint
            ):
                return False, f"Família incompatível: LoRA [{lora_family}] vs Modelo [{target_spec.family.value}]"

    lora_modalities = lora_metadata.get("compatible_modalities") or []
    if lora_modalities:
        target_modalities = [m.value for m in target_spec.modalities]
        if not any(m in target_modalities for m in lora_modalities):
            return False, f"Modalidade incompatível: LoRA suporta {lora_modalities}, modelo suporta {target_modalities}"

    lora_variant = (lora_metadata.get("variant") or "").lower()
    if lora_variant and lora_variant not in target_spec.key.lower():
        if lora_variant not in ("sdxl", "generic", "unknown", "5b", "14b", "2b", "095", "2"):
            return False, f"Variant incompatível: LoRA [{lora_variant}] vs Modelo [{target_spec.key}]"

    return True, "✅ Compatível"


__all__ = [
    "VideoModelFamily",
    "VideoModality",
    "VideoModelSpec",
    "LoRACompatSpec",
    "VIDEO_MODELS",
    "LEGACY_MODEL_ALIASES",
    "QUALITY_PROFILES",
    "CAMERA_PRESETS",
    "NEGATIVE_PRESETS",
    "VIDEO_STYLE_PRESETS",
    "VIDEO_LIGHTING_PRESETS",
    "VIDEO_ENVIRONMENT_PRESETS",
    "LORA_COMPAT_DB",
    "resolve_model_key",
    "resolve_profile_key",
    "resolve_camera_key",
    "resolve_negative_key",
    "get_model_spec",
    "get_models_by_family",
    "get_models_by_modality",
    "get_model_choices",
    "get_model_choices_filtered",
    "get_profile_steps",
    "get_profile_frames",
    "get_profile_seconds",
    "get_profile_resolution_scale",
    "compose_camera_prompt",
    "get_negative_prompt",
    "validate_lora_compatibility",
]
