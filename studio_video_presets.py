"""Presets expandidos para vídeo — perfis, câmeras, negativos, estilos, iluminação, ambiente."""
from studio_video_models import (
    QUALITY_PROFILES, CAMERA_PRESETS, NEGATIVE_PRESETS,
    VIDEO_STYLE_PRESETS, VIDEO_LIGHTING_PRESETS, VIDEO_ENVIRONMENT_PRESETS,
    get_profile_steps, get_profile_frames, get_profile_resolution_scale,
    compose_camera_prompt, get_negative_prompt,
)

# ============================================================
# EXPORTS DIRETOS DO studio_video_models
# ============================================================

profiles = QUALITY_PROFILES
basic = NEGATIVE_PRESETS["basic"]
presets = NEGATIVE_PRESETS
cameras = CAMERA_PRESETS

# Estilos, Iluminação, Ambiente para vídeo
STYLE_PRESETS = VIDEO_STYLE_PRESETS
LIGHTING_PRESETS = VIDEO_LIGHTING_PRESETS
ENVIRONMENT_PRESETS = VIDEO_ENVIRONMENT_PRESETS

# Funções utilitárias
def compose(prompt: str, camera: str) -> str:
    return compose_camera_prompt(prompt, camera)


# ============================================================
# PERFIS EXPANDIDOS COM MAIS OPÇÕES
# ============================================================

# Adicionar perfis extras para modelos específicos
EXTRA_PROFILES = {
    "ultra_fast_1s": {
        "label": "Ultra Rápido · 1s",
        "description": "Máxima velocidade para teste de composição",
        "frames": 25,
        "steps": {
            "Wan 2.2": 6,
            "CogVideoX": 4,
            "LTX Video": 2,
            "HunyuanVideo": 8,
            "Krea": 5,
            "MiniMax": 5,
        },
        "resolution_scale": 0.4,
    },
    "quality_10s": {
        "label": "Qualidade · 10s",
        "description": "Máxima qualidade para duração longa",
        "frames": 241,
        "steps": {
            "Wan 2.2": 50,
            "CogVideoX": 35,
            "LTX Video": 20,
            "HunyuanVideo": 50,
            "Krea": 40,
            "MiniMax": 40,
        },
        "resolution_scale": 1.0,
    },
    "hd_10s": {
        "label": "HD · 10s",
        "description": "Alta resolução + duração longa (experimental)",
        "frames": 241,
        "steps": {
            "Wan 2.2": 60,
            "CogVideoX": 40,
            "LTX Video": 24,
            "HunyuanVideo": 60,
            "Krea": 50,
            "MiniMax": 50,
        },
        "resolution_scale": 1.5,
    },
}

# Mesclar perfis extras
ALL_PROFILES = {**QUALITY_PROFILES, **EXTRA_PROFILES}


# ============================================================
# PRESETS DE CÂMERA EXPANDIDOS
# ============================================================

EXTRA_CAMERAS = {
    "handheld": "Subtle handheld camera movement, natural micro-shake, documentary style.",
    "crane_up": "Crane shot rising smoothly, revealing environment from above.",
    "crane_down": "Crane shot descending smoothly, approaching subject from above.",
    "zoom_in": "Slow optical zoom in, maintaining focus on subject.",
    "zoom_out": "Slow optical zoom out, revealing context.",
    "dutch_angle": "Tilted camera angle (15-30 degrees), dynamic tension.",
    "snappy": "Quick snappy camera moves, energetic pacing, music video style.",
    "fpv": "FPV drone flight, fast proximity maneuvers, immersive perspective.",
    "timelapse": "Timelapse photography, accelerated time, smooth motion.",
    "slowmo": "Slow motion, high frame rate capture, detailed motion.",
    "whip_pan": "Fast whip pan transition, motion blur, dynamic.",
    "rack_focus": "Rack focus pull, shifting focus between foreground and background.",
}

ALL_CAMERAS = {**CAMERA_PRESETS, **EXTRA_CAMERAS}


# ============================================================
# NEGATIVE PRESETS EXPANDIDOS
# ============================================================

EXTRA_NEGATIVES = {
    "anime": "3d render, photorealistic, realistic, photo, live action, bad lineart, broken lines, messy sketch, wrong anatomy",
    "cinematic": "amateur, handheld shake, auto-focus hunting, overexposed, underexposed, color cast, noise, grain, vignetting, bad composition",
    "portrait_video": "blurry face, distorted eyes, facial morphing, flicker, abrupt head turns, identity change, asymmetric face, bad anatomy, extra teeth, missing teeth",
    "landscape": "buildings, people, cars, artificial structures, watermark, text, title, credits, ui, hud",
    "abstract": "recognizable objects, faces, people, animals, text, logos, watermarks, realistic, photographic",
}

ALL_NEGATIVES = {**NEGATIVE_PRESETS, **EXTRA_NEGATIVES}


# ============================================================
# TEMPLATE DE PROMPTS PRONTOS (PARA INSERÇÃO RÁPIDA)
# ============================================================

PROMPT_TEMPLATES = {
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
# HELPERS PARA UI
# ============================================================

def get_all_profiles() -> Dict:
    return ALL_PROFILES


def get_all_cameras() -> Dict:
    return ALL_CAMERAS


def get_all_negatives() -> Dict:
    return ALL_NEGATIVES


def get_prompt_templates() -> Dict:
    return PROMPT_TEMPLATES


def get_profile_labels() -> List[str]:
    return [v["label"] for v in ALL_PROFILES.values()]


def get_camera_labels() -> List[str]:
    return list(ALL_CAMERAS.keys())


def get_negative_labels() -> List[str]:
    return list(ALL_NEGATIVES.keys())


def get_style_labels() -> List[str]:
    return list(STYLE_PRESETS.keys())


def get_lighting_labels() -> List[str]:
    return list(LIGHTING_PRESETS.keys())


def get_environment_labels() -> List[str]:
    return list(ENVIRONMENT_PRESETS.keys())


# ============================================================
# EXPORTS
# ============================================================

__all__ = [
    "profiles", "basic", "presets", "cameras",
    "STYLE_PRESETS", "LIGHTING_PRESETS", "ENVIRONMENT_PRESETS",
    "compose", "get_negative_prompt",
    "ALL_PROFILES", "ALL_CAMERAS", "ALL_NEGATIVES",
    "PROMPT_TEMPLATES",
    "get_all_profiles", "get_all_cameras", "get_all_negatives",
    "get_prompt_templates", "get_profile_labels", "get_camera_labels",
    "get_negative_labels", "get_style_labels", "get_lighting_labels",
    "get_environment_labels",
]