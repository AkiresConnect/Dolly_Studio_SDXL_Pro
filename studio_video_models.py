"""Modelos de vídeo V5.4 — Registry focado em Wan 2.2 e MiniMax H3 (sem modelos de imagem misturados ou legados obsoletos)."""
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class VideoModelFamily(str, Enum):
    WAN = "Wan 2.2"
    MINIMAX = "MiniMax H3"
    LTX = "LTX Video"
    HUNYUAN = "HunyuanVideo"


class VideoModality(str, Enum):
    T2V = "t2v"          # Text-to-Video
    I2V = "i2v"          # Image-to-Video
    TI2V = "ti2v"        # Text+Image-to-Video
    CONTROL = "control"  # First/Last Keyframe / Control


@dataclass
class VideoModelSpec:
    """Especificação completa de um modelo nativo de geração de vídeo."""
    key: str
    display_name: str
    family: VideoModelFamily
    repo_id: str
    pipeline_class_t2v: Optional[str] = None
    pipeline_class_i2v: Optional[str] = None
    pipeline_class_ti2v: Optional[str] = None
    modalities: List[VideoModality] = field(default_factory=lambda: [VideoModality.T2V, VideoModality.I2V])
    default_resolution: Tuple[int, int] = (832, 480)
    hd_resolution: Tuple[int, int] = (1280, 704)
    default_fps: int = 24
    min_frames: int = 17
    max_frames: int = 241
    vram_gb_min: int = 16
    vram_gb_recommended: int = 24
    supports_lora: bool = True
    supports_last_frame: bool = False
    supports_native_audio: bool = False
    is_modular: bool = False
    guidance_distilled: bool = False
    scheduler_class: Optional[str] = None
    scheduler_config: Dict[str, Any] = field(default_factory=dict)
    vae_class: Optional[str] = None
    vae_subfolder: str = "vae"
    vae_dtype: str = "float32"
    expand_timesteps: bool = False
    exclude_download_prefixes: Tuple[str, ...] = ()
    notes: str = ""
    experimental: bool = False
    featured: bool = False
    license: str = "Apache-2.0"
    tags: List[str] = field(default_factory=list)


# ============================================================
# REGISTRY V5.4 — FOCO MÁXIMO EM WAN 2.2 E MINIMAX H3
# ============================================================

VIDEO_MODELS: Dict[str, VideoModelSpec] = {
    # --- 1. WAN 2.2 TI2V 5B (Foco Principal · Versátil) ---
    "wan22_ti2v_5b": VideoModelSpec(
        key="wan22_ti2v_5b",
        display_name="⭐ Wan 2.2 · TI2V · 5B (T2V + I2V)",
        family=VideoModelFamily.WAN,
        repo_id="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        pipeline_class_t2v="WanPipeline",
        pipeline_class_i2v="WanImageToVideoPipeline",
        pipeline_class_ti2v="WanImageToVideoPipeline",
        modalities=[VideoModality.T2V, VideoModality.I2V, VideoModality.TI2V],
        default_resolution=(832, 480),
        hd_resolution=(1280, 704),
        default_fps=24,
        min_frames=17,
        max_frames=241,
        vram_gb_min=16,
        vram_gb_recommended=24,
        supports_lora=True,
        scheduler_class="UniPCMultistepScheduler",
        scheduler_config={"flow_shift": 5.0},
        vae_class="AutoencoderKLWan",
        vae_dtype="float32",
        expand_timesteps=True,
        featured=True,
        notes="Motor versátil Wan 2.2 5B: aceita Texto, Imagem ou Texto+Imagem com excelente custo/benefício e amplo suporte a LoRAs.",
        tags=["featured", "official", "versatile", "camera-control", "production-ready"],
    ),

    # --- 2. MINIMAX H3 (Foco Principal · Vídeo + Áudio Sincronizado + First/Last Keyframe) ---
    "minimax_h3": VideoModelSpec(
        key="minimax_h3",
        display_name="⭐ MiniMax H3 · Vídeo + Áudio (T2VA / Keyframes)",
        family=VideoModelFamily.MINIMAX,
        repo_id="MiniMaxAI/MiniMax-H3",
        pipeline_class_t2v="ModularPipeline",
        pipeline_class_i2v="ModularPipeline",
        pipeline_class_ti2v="ModularPipeline",
        modalities=[VideoModality.T2V, VideoModality.I2V, VideoModality.TI2V, VideoModality.CONTROL],
        default_resolution=(960, 544),
        hd_resolution=(1344, 768),
        default_fps=24,
        min_frames=124,
        max_frames=243,
        vram_gb_min=24,
        vram_gb_recommended=40,
        supports_lora=True,
        supports_last_frame=True,
        supports_native_audio=True,
        is_modular=True,
        guidance_distilled=True,
        exclude_download_prefixes=("FL2VA/", "Ref2VA/", "transformer_ref/"),
        featured=True,
        notes="MiniMax H3 oficial (ModularPipeline): gera vídeo e trilha estéreo sincronizada em passe único (CFG destilado) com suporte a foto inicial e quadro final.",
        tags=["featured", "audio-video", "keyframe-conditioning", "high-quality"],
    ),

    # --- 3. WAN 2.2 T2V 14B ---
    "wan22_t2v_14b": VideoModelSpec(
        key="wan22_t2v_14b",
        display_name="⭐ Wan 2.2 · T2V · 14B (Alta Qualidade)",
        family=VideoModelFamily.WAN,
        repo_id="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        pipeline_class_t2v="WanPipeline",
        pipeline_class_i2v=None,
        modalities=[VideoModality.T2V],
        default_resolution=(1280, 704),
        hd_resolution=(1280, 704),
        default_fps=24,
        min_frames=17,
        max_frames=241,
        vram_gb_min=32,
        vram_gb_recommended=48,
        supports_lora=True,
        scheduler_class="UniPCMultistepScheduler",
        scheduler_config={"flow_shift": 5.0},
        vae_class="AutoencoderKLWan",
        vae_dtype="float32",
        expand_timesteps=False,
        featured=True,
        notes="Wan 2.2 A14B dedicado a Texto → Vídeo em alta definição. Recomendado A100 40GB+ ou CPU Offload + 8-bit.",
        tags=["featured", "official", "high-quality", "t2v-only"],
    ),

    # --- 4. WAN 2.2 I2V 14B ---
    "wan22_i2v_14b": VideoModelSpec(
        key="wan22_i2v_14b",
        display_name="⭐ Wan 2.2 · I2V · 14B (Animação HD)",
        family=VideoModelFamily.WAN,
        repo_id="Wan-AI/Wan2.2-I2V-A14B-Diffusers",
        pipeline_class_t2v=None,
        pipeline_class_i2v="WanImageToVideoPipeline",
        modalities=[VideoModality.I2V],
        default_resolution=(1280, 704),
        hd_resolution=(1280, 704),
        default_fps=24,
        min_frames=17,
        max_frames=241,
        vram_gb_min=32,
        vram_gb_recommended=48,
        supports_lora=True,
        scheduler_class="UniPCMultistepScheduler",
        scheduler_config={"flow_shift": 5.0},
        vae_class="AutoencoderKLWan",
        vae_dtype="float32",
        expand_timesteps=False,
        featured=True,
        notes="Wan 2.2 A14B dedicado a Imagem → Vídeo em alta definição. Recomendado A100 40GB+ ou CPU Offload + 8-bit.",
        tags=["featured", "official", "high-quality", "i2v-only"],
    ),

    # --- 5. LTX VIDEO 2.0 ---
    "ltx_video_2": VideoModelSpec(
        key="ltx_video_2",
        display_name="LTX Video · 2.0 (Rápido · Keyframes)",
        family=VideoModelFamily.LTX,
        repo_id="Lightricks/LTX-2",
        pipeline_class_t2v="LTX2Pipeline",
        pipeline_class_i2v="LTX2ImageToVideoPipeline",
        modalities=[VideoModality.T2V, VideoModality.I2V, VideoModality.CONTROL],
        default_resolution=(768, 512),
        hd_resolution=(1024, 576),
        default_fps=24,
        min_frames=9,
        max_frames=241,
        vram_gb_min=16,
        vram_gb_recommended=24,
        supports_lora=True,
        supports_last_frame=True,
        supports_native_audio=True,
        scheduler_class="FlowMatchEulerDiscreteScheduler",
        notes="LTX Video 2.0 rápido com suporte a condicionamento de frame inicial/final e áudio sincronizado.",
        tags=["fast", "keyframe-conditioning"],
    ),

    # --- 6. HUNYUAN VIDEO ---
    "hunyuan_video": VideoModelSpec(
        key="hunyuan_video",
        display_name="HunyuanVideo · T2V (A100 40/80GB)",
        family=VideoModelFamily.HUNYUAN,
        repo_id="hunyuanvideo-community/HunyuanVideo",
        pipeline_class_t2v="HunyuanVideoPipeline",
        modalities=[VideoModality.T2V],
        default_resolution=(1280, 720),
        hd_resolution=(1280, 720),
        default_fps=24,
        min_frames=17,
        max_frames=241,
        vram_gb_min=40,
        vram_gb_recommended=80,
        supports_lora=True,
        scheduler_class="FlowMatchEulerDiscreteScheduler",
        experimental=True,
        notes="Modelo pesado Texto → Vídeo (requer A100 40/80GB ou H100).",
        tags=["high-quality", "t2v-only", "heavy"],
    ),
}

# Aliases legados para retrocompatibilidade com JSONs salvos anteriormente
LEGACY_MODEL_ALIASES: Dict[str, str] = {
    "Wan 2.2 · 5B": "wan22_ti2v_5b",
    "Wan 2.2 · TI2V · 5B": "wan22_ti2v_5b",
    "⭐ Wan 2.2 · TI2V · 5B (T2V + I2V)": "wan22_ti2v_5b",
    "Wan 2.2 · A14B": "wan22_t2v_14b",
    "Wan 2.2 · T2V · 14B": "wan22_t2v_14b",
    "Wan 2.2 · I2V · 14B": "wan22_i2v_14b",
    "MiniMax H3": "minimax_h3",
    "⭐ MiniMax H3 · Vídeo + Áudio (T2VA / Keyframes)": "minimax_h3",
    "LTX Video · 2.0": "ltx_video_2",
    "HunyuanVideo": "hunyuan_video",
}


# ============================================================
# PERFIS DE QUALIDADE POR FAMÍLIA DE VÍDEO
# ============================================================

QUALITY_PROFILES: Dict[str, Dict[str, Any]] = {
    "preview_1s": {
        "label": "Prévia · 1s",
        "description": "Teste rápido de composição e movimento",
        "seconds": 1,
        "frames": 25,
        "steps": {
            VideoModelFamily.WAN: 12,
            VideoModelFamily.MINIMAX: 12,
            VideoModelFamily.LTX: 8,
            VideoModelFamily.HUNYUAN: 12,
        },
        "resolution_scale": 0.5,
    },
    "fast_2s": {
        "label": "Rápido · 2s",
        "description": "Iteração rápida com boa qualidade",
        "seconds": 2,
        "frames": 49,
        "steps": {
            VideoModelFamily.WAN: 18,
            VideoModelFamily.MINIMAX: 18,
            VideoModelFamily.LTX: 14,
            VideoModelFamily.HUNYUAN: 18,
        },
        "resolution_scale": 0.75,
    },
    "standard_5s": {
        "label": "Padrão · 5s",
        "description": "Qualidade balanceada para produção geral",
        "seconds": 5,
        "frames": 121,
        "steps": {
            VideoModelFamily.WAN: 30,
            VideoModelFamily.MINIMAX: 28,
            VideoModelFamily.LTX: 22,
            VideoModelFamily.HUNYUAN: 28,
        },
        "resolution_scale": 1.0,
    },
    "hd_5s": {
        "label": "HD · 5s",
        "description": "Alta resolução nativa (704p/768p) para produção",
        "seconds": 5,
        "frames": 121,
        "steps": {
            VideoModelFamily.WAN: 40,
            VideoModelFamily.MINIMAX: 36,
            VideoModelFamily.LTX: 30,
            VideoModelFamily.HUNYUAN: 35,
        },
        "resolution_scale": 1.5,
    },
    "long_10s": {
        "label": "Longa · 10s",
        "description": "Duração estendida (10s · 241 quadros)",
        "seconds": 10,
        "frames": 241,
        "steps": {
            VideoModelFamily.WAN: 50,
            VideoModelFamily.MINIMAX: 40,
            VideoModelFamily.LTX: 30,
            VideoModelFamily.HUNYUAN: 45,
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
    return 28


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
    return f"{cam} {user_prompt}".strip() if cam else (user_prompt or "").strip()


def compose_video_final_prompt(user_prompt: str, camera_key: str, lora_triggers: str = "") -> str:
    """Combina movimento de câmera + triggers de LoRAs de vídeo ativas + cena principal sem duplicatas."""
    cam = CAMERA_PRESETS.get(resolve_camera_key(camera_key), "").strip()
    trig = (lora_triggers or "").strip()
    body = (user_prompt or "").strip()
    parts = [p for p in (cam, trig, body) if p]
    return " ".join(parts).strip() if len(parts) <= 1 else (f"{cam} " if cam else "") + ", ".join(
        p for p in (trig, body) if p
    )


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
    weight_range: Tuple[float, float] = (0.05, 1.5)
    notes: str = ""


LORA_COMPAT_DB: Dict[str, LoRACompatSpec] = {
    "wan22_cinematic_light": LoRACompatSpec(
        model_key="wan22_ti2v_5b",
        base_model_hint="Wan2.2-TI2V-5B",
        trigger_words=["cinematic lighting", "volumetric", "rim light"],
        compatible_families=[VideoModelFamily.WAN],
        compatible_modalities=[VideoModality.T2V, VideoModality.I2V, VideoModality.TI2V],
    ),
    "wan22_motion_camera": LoRACompatSpec(
        model_key="wan22_ti2v_5b",
        base_model_hint="Wan2.2-TI2V-5B",
        trigger_words=["dynamic motion", "smooth tracking"],
        compatible_families=[VideoModelFamily.WAN],
        compatible_modalities=[VideoModality.T2V, VideoModality.I2V],
    ),
    "minimax_h3_cinema": LoRACompatSpec(
        model_key="minimax_h3",
        base_model_hint="MiniMax-H3",
        trigger_words=["cinematic", "film grain"],
        compatible_families=[VideoModelFamily.MINIMAX],
        compatible_modalities=[VideoModality.T2V, VideoModality.I2V, VideoModality.TI2V],
    ),
}


def validate_lora_compatibility(
    lora_metadata: Dict[str, Any],
    target_model_key: str,
) -> Tuple[bool, str]:
    """Valida se um LoRA de vídeo é compatível com o modelo alvo."""
    target_spec = get_model_spec(target_model_key)
    if not target_spec:
        return False, f"Modelo alvo '{target_model_key}' não encontrado no registry."

    lora_family = (lora_metadata.get("family") or lora_metadata.get("model") or "").lower()
    target_family = target_spec.family.value.lower()

    if lora_family and lora_family not in ("não identificada", "nao identificada", "unknown"):
        if target_family not in lora_family and lora_family not in target_family:
            # Aceita alias "wan" <-> "wan 2.2" e "minimax" <-> "minimax h3"
            if not (
                ("wan" in lora_family and "wan" in target_family)
                or ("minimax" in lora_family and "minimax" in target_family)
                or ("ltx" in lora_family and "ltx" in target_family)
                or ("hunyuan" in lora_family and "hunyuan" in target_family)
            ):
                return False, f"Família incompatível: LoRA [{lora_family}] vs Modelo [{target_spec.family.value}]"

    target_specific = (lora_metadata.get("model_target") or "").strip()
    if target_specific and target_specific not in ("Todos da família", ""):
        resolved_target = resolve_model_key(target_specific)
        if resolved_target in VIDEO_MODELS and resolved_target != target_spec.key:
            return False, f"LoRA catalogado especificamente para {target_specific}."

    lora_modalities = lora_metadata.get("compatible_modalities") or []
    if lora_modalities:
        target_modalities = [m.value for m in target_spec.modalities]
        if not any(m in target_modalities for m in lora_modalities):
            return False, f"Modalidade incompatível: LoRA suporta {lora_modalities}, modelo suporta {target_modalities}"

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
    "compose_video_final_prompt",
    "get_negative_prompt",
    "validate_lora_compatibility",
]
