"""Presets expandidos para vídeo — perfis, câmeras, negativos, estilos, iluminação, ambiente e templates."""
from typing import Any, Dict, List, Tuple

from studio_video_models import (
    CAMERA_PRESETS,
    NEGATIVE_PRESETS,
    QUALITY_PROFILES,
    VIDEO_ENVIRONMENT_PRESETS,
    VIDEO_LIGHTING_PRESETS,
    VIDEO_STYLE_PRESETS,
    VideoModelFamily,
    compose_camera_prompt,
    get_negative_prompt,
    get_profile_frames,
    get_profile_resolution_scale,
    get_profile_seconds,
    get_profile_steps,
)

# ============================================================
# PERFIS EXPANDIDOS COM MAIS OPÇÕES
# ============================================================

EXTRA_PROFILES: Dict[str, Dict[str, Any]] = {
    "ultra_fast_1s": {
        "label": "Ultra Rápido · 1s",
        "description": "Máxima velocidade para teste de composição",
        "seconds": 1,
        "frames": 25,
        "steps": {
            VideoModelFamily.WAN: 6,
            VideoModelFamily.COGVIDEO: 4,
            VideoModelFamily.LTX: 4,
            VideoModelFamily.HUNYUAN: 8,
            VideoModelFamily.KREA: 5,
            VideoModelFamily.MINIMAX: 5,
            VideoModelFamily.FLUX: 4,
            VideoModelFamily.QWEN: 6,
            VideoModelFamily.ZIMAGE: 4,
        },
        "resolution_scale": 0.4,
    },
    "quality_10s": {
        "label": "Qualidade · 10s",
        "description": "Máxima qualidade para duração longa",
        "seconds": 10,
        "frames": 241,
        "steps": {
            VideoModelFamily.WAN: 50,
            VideoModelFamily.COGVIDEO: 35,
            VideoModelFamily.LTX: 24,
            VideoModelFamily.HUNYUAN: 50,
            VideoModelFamily.KREA: 40,
            VideoModelFamily.MINIMAX: 40,
            VideoModelFamily.FLUX: 24,
            VideoModelFamily.QWEN: 28,
            VideoModelFamily.ZIMAGE: 9,
        },
        "resolution_scale": 1.0,
    },
    "hd_10s": {
        "label": "HD · 10s",
        "description": "Alta resolução + duração longa (experimental)",
        "seconds": 10,
        "frames": 241,
        "steps": {
            VideoModelFamily.WAN: 60,
            VideoModelFamily.COGVIDEO: 40,
            VideoModelFamily.LTX: 28,
            VideoModelFamily.HUNYUAN: 60,
            VideoModelFamily.KREA: 50,
            VideoModelFamily.MINIMAX: 50,
            VideoModelFamily.FLUX: 28,
            VideoModelFamily.QWEN: 32,
            VideoModelFamily.ZIMAGE: 9,
        },
        "resolution_scale": 1.5,
    },
}

QUALITY_PROFILES.update(EXTRA_PROFILES)
ALL_PROFILES: Dict[str, Dict[str, Any]] = QUALITY_PROFILES


# ============================================================
# PRESETS DE CÂMERA EXPANDIDOS
# ============================================================

EXTRA_CAMERAS: Dict[str, str] = {
    "fpv": "FPV drone flight, fast proximity maneuvers, immersive perspective.",
    "timelapse": "Timelapse photography, accelerated time, smooth motion.",
    "slowmo": "Slow motion, high frame rate capture, detailed motion.",
    "whip_pan": "Fast whip pan transition, motion blur, dynamic.",
    "rack_focus": "Rack focus pull, shifting focus between foreground and background.",
}

CAMERA_PRESETS.update(EXTRA_CAMERAS)
ALL_CAMERAS: Dict[str, str] = CAMERA_PRESETS

CAMERA_DISPLAY_NAMES: Dict[str, str] = {
    "free": "Livre",
    "locked": "Tripé Fixo",
    "full_body": "Corpo Inteiro (Tracking)",
    "orbit": "Órbita Lateral",
    "push_in": "Push-In Suave",
    "lateral_track": "Tracking Lateral",
    "dolly_out": "Dolly Out (Recuo)",
    "aerial": "Drone / Aérea",
    "macro": "Macro Close-Up",
    "handheld": "Handheld (Documentário)",
    "crane_up": "Grua Subindo (Crane Up)",
    "crane_down": "Grua Descendo (Crane Down)",
    "zoom_in": "Zoom Óptico In",
    "zoom_out": "Zoom Óptico Out",
    "dutch_angle": "Dutch Angle (Inclinado)",
    "snappy": "Movimento Rápido (Videoclipe)",
    "fpv": "Drone FPV Imersivo",
    "timelapse": "Timelapse",
    "slowmo": "Câmera Lenta (Slow Motion)",
    "whip_pan": "Whip Pan Dinâmico",
    "rack_focus": "Rack Focus (Troca de Foco)",
}


# ============================================================
# NEGATIVE PRESETS EXPANDIDOS
# ============================================================

EXTRA_NEGATIVES: Dict[str, str] = {
    "portrait_video": (
        "blurry face, distorted eyes, facial morphing, flicker, abrupt head turns, "
        "identity change, asymmetric face, bad anatomy, extra teeth, missing teeth"
    ),
    "landscape": "buildings, people, cars, artificial structures, watermark, text, title, credits, ui, hud",
    "abstract": "recognizable objects, faces, people, animals, text, logos, watermarks, realistic, photographic",
}

NEGATIVE_PRESETS.update(EXTRA_NEGATIVES)
ALL_NEGATIVES: Dict[str, str] = NEGATIVE_PRESETS

NEGATIVE_DISPLAY_NAMES: Dict[str, str] = {
    "basic": "Básico",
    "detailed": "Detalhado",
    "cinematic": "Cinemático",
    "portrait": "Retrato",
    "portrait_video": "Retrato em Movimento",
    "walking": "Caminhada / Corpo",
    "vehicle": "Veículos",
    "anime": "Anime / 2D",
    "landscape": "Paisagem Limpa",
    "abstract": "Abstrato",
}

# Exports compatíveis
profiles = ALL_PROFILES
basic = ALL_NEGATIVES["basic"]
presets = ALL_NEGATIVES
cameras = ALL_CAMERAS
STYLE_PRESETS = VIDEO_STYLE_PRESETS
LIGHTING_PRESETS = VIDEO_LIGHTING_PRESETS
ENVIRONMENT_PRESETS = VIDEO_ENVIRONMENT_PRESETS


def compose(prompt: str, camera: str) -> str:
    return compose_camera_prompt(prompt, camera)


# ============================================================
# TEMPLATES DE PROMPTS PRONTOS
# ============================================================

PROMPT_TEMPLATES: Dict[str, Dict[str, str]] = {
    "Cinematic Landscape": {
        "prompt": "Epic cinematic landscape, vast mountains, dramatic clouds, golden hour lighting, volumetric fog, 8k",
        "camera": "aerial",
        "style": "Cinematográfico",
        "lighting": "Golden Hour",
        "environment": "Montanhas",
        "negative": "buildings, people, cars, artificial, watermark",
    },
    "Character Portrait": {
        "prompt": "Beautiful portrait of a young woman, detailed eyes, natural skin texture, soft smile, cinematic lighting",
        "camera": "macro",
        "style": "Fotorrealista",
        "lighting": "Estúdio",
        "environment": "Livre",
        "negative": "blurry face, distorted eyes, facial morphing, bad anatomy",
    },
    "Sci-Fi City Flythrough": {
        "prompt": "Futuristic cyberpunk city, neon lights, flying cars, towering skyscrapers, rain, volumetric lighting, blade runner aesthetic",
        "camera": "fpv",
        "style": "Cyberpunk",
        "lighting": "Neon",
        "environment": "Cyberpunk",
        "negative": "daylight, bright, cartoon, anime, low quality",
    },
    "Fantasy Creature": {
        "prompt": "Majestic dragon flying over fantasy kingdom, detailed scales, wings spread, magical atmosphere, ethereal lighting",
        "camera": "orbit",
        "style": "Fantasia Épica",
        "lighting": "Volumétrica",
        "environment": "Fantasia",
        "negative": "human, realistic photo, bad anatomy, deformed wings",
    },
    "Product Commercial": {
        "prompt": "Luxury watch on marble surface, macro close-up, dramatic lighting, reflections, premium quality, commercial photography",
        "camera": "macro",
        "style": "Cinematográfico",
        "lighting": "Chiaroscuro",
        "environment": "Livre",
        "negative": "fingers, hands, people, watermark, text, logo",
    },
    "Dance Performance": {
        "prompt": "Professional dancer mid-performance, dynamic pose, motion blur, stage lighting, elegant movement, flowing fabric",
        "camera": "lateral_track",
        "style": "Cinematográfico",
        "lighting": "Estúdio",
        "environment": "Livre",
        "negative": "static, stiff, bad anatomy, extra limbs, frozen",
    },
    "Nature Timelapse": {
        "prompt": "Clouds moving over mountain peaks, timelapse, dramatic sky, changing light, 4k cinematic",
        "camera": "locked",
        "style": "Cinematográfico",
        "lighting": "Natural",
        "environment": "Montanhas",
        "negative": "people, buildings, cars, artificial, fast motion",
    },
    "Underwater Scene": {
        "prompt": "Coral reef underwater, tropical fish, rays of light through water, crystal clear, marine life, 8k",
        "camera": "push_in",
        "style": "Fotorrealista",
        "lighting": "Volumétrica",
        "environment": "Subaquático",
        "negative": "above water, surface, people, artificial, blurry",
    },
    "Retro Arcade": {
        "prompt": "1980s arcade room, neon glow, CRT monitors, pixel art games, nostalgic atmosphere, vaporwave aesthetic",
        "camera": "handheld",
        "style": "Vintage",
        "lighting": "Neon",
        "environment": "Livre",
        "negative": "modern, hd, photorealistic, clean, sterile",
    },
    "Abstract Art": {
        "prompt": "Abstract fluid simulation, colorful ink in water, organic shapes, flowing motion, 4k, artistic",
        "camera": "locked",
        "style": "Abstrato",
        "lighting": "Volumétrica",
        "environment": "Livre",
        "negative": "recognizable objects, faces, people, text, watermarks",
    },
}


# ============================================================
# HELPERS PARA UI GRADIO
# ============================================================

def get_all_profiles() -> Dict[str, Dict[str, Any]]:
    return ALL_PROFILES


def get_all_cameras() -> Dict[str, str]:
    return ALL_CAMERAS


def get_all_negatives() -> Dict[str, str]:
    return ALL_NEGATIVES


def get_prompt_templates() -> Dict[str, Dict[str, str]]:
    return PROMPT_TEMPLATES


def get_profile_choices() -> List[Tuple[str, str]]:
    return [(v["label"], k) for k, v in ALL_PROFILES.items()]


def get_camera_choices() -> List[Tuple[str, str]]:
    return [(CAMERA_DISPLAY_NAMES.get(k, k), k) for k in ALL_CAMERAS.keys()]


def get_negative_choices() -> List[Tuple[str, str]]:
    return [(NEGATIVE_DISPLAY_NAMES.get(k, k), k) for k in ALL_NEGATIVES.keys()]


def get_profile_labels() -> List[Tuple[str, str]]:
    return get_profile_choices()


def get_camera_labels() -> List[Tuple[str, str]]:
    return get_camera_choices()


def get_negative_labels() -> List[Tuple[str, str]]:
    return get_negative_choices()


def get_style_labels() -> List[str]:
    return list(STYLE_PRESETS.keys())


def get_lighting_labels() -> List[str]:
    return list(LIGHTING_PRESETS.keys())


def get_environment_labels() -> List[str]:
    return list(ENVIRONMENT_PRESETS.keys())


__all__ = [
    "profiles",
    "basic",
    "presets",
    "cameras",
    "STYLE_PRESETS",
    "LIGHTING_PRESETS",
    "ENVIRONMENT_PRESETS",
    "compose",
    "get_negative_prompt",
    "get_profile_steps",
    "get_profile_frames",
    "get_profile_seconds",
    "get_profile_resolution_scale",
    "ALL_PROFILES",
    "ALL_CAMERAS",
    "ALL_NEGATIVES",
    "PROMPT_TEMPLATES",
    "get_all_profiles",
    "get_all_cameras",
    "get_all_negatives",
    "get_prompt_templates",
    "get_profile_choices",
    "get_camera_choices",
    "get_negative_choices",
    "get_profile_labels",
    "get_camera_labels",
    "get_negative_labels",
    "get_style_labels",
    "get_lighting_labels",
    "get_environment_labels",
]
