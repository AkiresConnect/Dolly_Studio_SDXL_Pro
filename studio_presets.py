"""Presets para geração de imagem (SDXL) — estilos, câmeras, iluminação, ambiente, prompts positivos."""
from typing import Dict, List

# ============================================================
# PRESETS DE PROMPT POSITIVO (Caixa 4 - Detalhes técnicos)
# ============================================================

DEFAULT_POSITIVE_PRESETS = {
    "Vazio (100% Manual)": "",
    "Fotografia Profissional": "professional photography, 8k uhd, dslr, raw photo, highly detailed, sharp focus",
    "Cinematográfico": "cinematic, filmic, movie still, anamorphic lens, color grading, dramatic lighting, 21:9",
    "Retrato Estúdio": "studio portrait, softbox lighting, beauty dish, catchlights, 85mm lens, f/1.8, skin texture",
    "Paisagem Épica": "epic landscape, vast scenery, golden hour, dramatic sky, volumetric clouds, 16k",
    "Macro Detalhada": "macro photography, extreme close-up, focus stacking, intricate details, shallow depth of field",
    "Low Key / Noir": "low key lighting, noir atmosphere, high contrast, rim light, shadows, mysterious mood",
    "High Key / Brilhante": "high key lighting, bright, airy, soft shadows, ethereal, optimistic mood",
    "Neon / Cyberpunk": "neon lights, cyberpunk aesthetic, futuristic city, rain, reflections, volumetric fog, blade runner",
    "Fantasia Épica": "epic fantasy, magical atmosphere, ethereal lighting, floating particles, ancient ruins, mythical",
    "Anime / Ilustração": "anime style, cel shaded, vibrant colors, clean lineart, key visual, studio ghibli style",
    "Arte Digital Conceitual": "concept art, digital painting, artstation trending, greg rutkowski, alphonse mucha, intricate",
    "Vintage / Analógico": "vintage photography, film grain, analog, kodak portra 400, nostalgic, retro aesthetic",
    "Produto Comercial": "product photography, commercial, clean background, studio lighting, sharp details, 8k",
    "Arquitetura": "architectural photography, wide angle, perspective correction, clean lines, geometric, 8k",
    "Automotivo": "automotive photography, car showroom, dramatic lighting, reflections, polished paint, 8k",
    "Moda / Editorial": "fashion editorial, high fashion, vogue style, dramatic pose, avant-garde, professional lighting",
    "Esportivo / Ação": "sports photography, action shot, frozen motion, dynamic angle, motion blur, high shutter speed",
    "Subaquático": "underwater photography, crystal clear water, caustics, marine life, coral reef, natural light",
    "Espacial / Sci-Fi": "space art, sci-fi, nebulae, galaxies, planets, stars, cosmic scale, futuristic, unreal engine 5",
    "Terror / Sombrio": "horror atmosphere, dark, ominous, fog, silhouettes, unsettling, volumetric lighting, cinematic",
    "Abstrato / Artístico": "abstract art, non-representational, colors, shapes, forms, fluid simulation, artistic",
}

# ============================================================
# STYLE PRESETS (Estilo artístico)
# ============================================================

STYLE_PRESETS = {
    "Livre (sem estilo extra)": "",
    "Fotografia Profissional": "professional photography, 8k uhd, dslr, raw photo, highly detailed, sharp focus",
    "Cinematográfico": "cinematic, filmic, movie still, anamorphic lens, color grading, dramatic lighting",
    "Retrato Estúdio": "studio portrait, softbox lighting, beauty dish, catchlights, 85mm lens, f/1.8",
    "Paisagem Épica": "epic landscape, vast scenery, golden hour, dramatic sky, volumetric clouds",
    "Macro Detalhada": "macro photography, extreme close-up, focus stacking, intricate details",
    "Low Key / Noir": "low key lighting, noir atmosphere, high contrast, rim light, shadows",
    "High Key / Brilhante": "high key lighting, bright, airy, soft shadows, ethereal",
    "Neon / Cyberpunk": "neon lights, cyberpunk aesthetic, futuristic city, rain, reflections, volumetric fog",
    "Fantasia Épica": "epic fantasy, magical atmosphere, ethereal lighting, floating particles",
    "Anime / Ilustração": "anime style, cel shaded, vibrant colors, clean lineart, key visual",
    "Arte Digital": "concept art, digital painting, artstation trending, greg rutkowski, alphonse mucha",
    "Vintage / Analógico": "vintage photography, film grain, analog, kodak portra 400, nostalgic",
    "Produto Comercial": "product photography, commercial, clean background, studio lighting, sharp details",
    "Arquitetura": "architectural photography, wide angle, perspective correction, clean lines",
    "Automotivo": "automotive photography, car showroom, dramatic lighting, reflections, polished paint",
    "Moda / Editorial": "fashion editorial, high fashion, vogue style, dramatic pose, avant-garde",
    "Esportivo / Ação": "sports photography, action shot, frozen motion, dynamic angle, motion blur",
    "Subaquático": "underwater photography, crystal clear water, caustics, marine life, coral reef",
    "Espacial / Sci-Fi": "space art, sci-fi, nebulae, galaxies, planets, stars, cosmic scale",
    "Terror / Sombrio": "horror atmosphere, dark, ominous, fog, silhouettes, unsettling, volumetric lighting",
    "Abstrato / Artístico": "abstract art, non-representational, colors, shapes, forms, fluid simulation",
}

# ============================================================
# CAMERA PRESETS (Lente / Enquadramento)
# ============================================================

CAMERA_PRESETS = {
    "Livre": "",
    "Grande Angular (14-24mm)": "ultra wide angle, 14mm, expansive view, dramatic perspective",
    "Wide (24-35mm)": "wide angle, 24mm, environmental context, storytelling",
    "Normal (50mm)": "standard lens, 50mm, natural perspective, human eye view",
    "Retrato Curto (85mm)": "portrait lens, 85mm, flattering compression, beautiful bokeh",
    "Retrato Longo (135mm)": "telephoto portrait, 135mm, strong compression, creamy background",
    "Teleobjetiva (200mm+)": "telephoto, 200mm, compressed perspective, subject isolation",
    "Macro (100mm)": "macro lens, 100mm, 1:1 magnification, extreme detail",
    "Olho de Peixe (8-15mm)": "fisheye lens, 180° view, creative distortion, immersive",
    "Tilt-Shift": "tilt-shift lens, miniature effect, selective focus, architectural correction",
    "Drone / Aérea": "aerial drone shot, bird's eye view, top-down perspective, vast landscape",
    "Close-up Extremo": "extreme close-up, filling frame, intimate detail, texture focus",
    "Plano Americano": "medium shot, cowboy shot, knees up, classic western framing",
    "Plano Geral": "wide shot, establishing shot, full environment, context",
    "Primeiro Plano": "close-up, face/shoulders, emotional intimacy, detail focus",
    "Detalhe": "detail shot, insert shot, specific object focus, narrative emphasis",
}

# ============================================================
# LIGHTING PRESETS (Iluminação)
# ============================================================

LIGHTING_PRESETS = {
    "Livre": "",
    "Natural / Sol": "natural sunlight, directional light, soft shadows, outdoor",
    "Golden Hour": "golden hour, warm golden light, long shadows, magical atmosphere",
    "Blue Hour": "blue hour, twilight, cool tones, city lights, serene",
    "Estúdio (Softbox)": "studio lighting, softbox, key light, fill light, controlled shadows",
    "Estúdio (Beauty Dish)": "beauty dish lighting, crisp shadows, defined cheekbones, fashion",
    "Ring Light": "ring light, even illumination, catchlights in eyes, beauty",
    "Volumétrica / God Rays": "volumetric lighting, god rays, light shafts, atmospheric, dust motes",
    "Neon / Colorida": "neon lighting, colorful gels, cyberpunk, vibrant colors, night",
    "Chiaroscuro": "chiaroscuro, dramatic contrast, strong directional light, deep shadows",
    "Silhueta / Contrajato": "backlit, silhouette, rim light, glowing edges, against light",
    "Noturna / Lua": "moonlight, starry night, low key, cool tones, mysterious",
    "Nublado / Difusa": "overcast, diffused light, soft shadows, even exposure, muted",
    "Luz Dura / Meio-dia": "hard sunlight, harsh shadows, high contrast, defined texture",
    "Candlelight / Velas": "candlelight, warm flickering glow, intimate, low light",
    "Luz de Emergência": "emergency lighting, red/blue flashes, dramatic, tense atmosphere",
    "Bioluminescência": "bioluminescence, glowing organisms, magical, underwater, fantasy",
}

# ============================================================
# ENVIRONMENT PRESETS (Cenário / Ambiente)
# ============================================================

ENVIRONMENT_PRESETS = {
    "Livre": "",
    "Floresta Densa": "dense forest, ancient trees, moss, ferns, dappled light, mysterious",
    "Jungla Tropical": "tropical jungle, vines, exotic plants, humidity, vibrant green, wildlife",
    "Montanhas / Alpes": "mountains, peaks, alpine meadows, rocky cliffs, majestic, crisp air",
    "Deserto / Dunas": "desert, sand dunes, heat haze, vast expanse, minimal, golden hour",
    "Praia / Oceano": "beach, ocean waves, golden sand, horizon, sea spray, serene",
    "Cidade Urbana": "urban city, buildings, streets, metropolitan, modern architecture, busy",
    "Cidade Cyberpunk": "cyberpunk city, neon, rain, holograms, towering skyscrapers, dystopian",
    "Espaço / Cosmos": "space, stars, galaxies, nebulae, planets, cosmic scale, infinite",
    "Subaquático": "underwater, coral reef, marine life, caustics, blue water, ethereal",
    "Ruínas Antigas": "ancient ruins, crumbling stone, overgrown, mysterious, historical",
    "Castelo Medieval": "castle, medieval, fortress, stone walls, towers, fog, fantasy",
    "Laboratório Futurista": "laboratory, scientific equipment, sterile, holographic displays, sci-fi",
    "Nave Espacial": "spaceship interior, sci-fi, corridors, panels, viewscreens, futuristic",
    "Pós-Apocalíptico": "post-apocalyptic, ruins, abandoned, decay, nature reclaiming, desolate",
    "Reino Fantasia": "fantasy realm, magical, floating islands, ethereal, glowing flora, otherworldly",
    "Caverna / Subterrâneo": "cave, underground, stalactites, bioluminescence, dark, claustrophobic",
    "Vila Medieval": "medieval village, cobblestone, timber frames, market square, cozy",
    "Estação Espacial": "space station, orbital, zero gravity, earth view, high tech",
    "Mundo dos Sonhos": "dreamscape, surreal, floating, impossible geometry, ethereal colors",
}

# ============================================================
# HELPER: Montar string técnica a partir dos assistants
# ============================================================

def build_tech_string_from_assistants(style_key: str, cam_key: str, light_key: str) -> str:
    parts = []
    if style_key and style_key != "Livre (sem estilo extra)":
        parts.append(STYLE_PRESETS.get(style_key, ""))
    if cam_key and cam_key != "Livre":
        parts.append(CAMERA_PRESETS.get(cam_key, ""))
    if light_key and light_key != "Livre":
        parts.append(LIGHTING_PRESETS.get(light_key, ""))
    return ", ".join(p for p in parts if p)


# ============================================================
# EXPORTS
# ============================================================

__all__ = [
    "DEFAULT_POSITIVE_PRESETS",
    "STYLE_PRESETS", "CAMERA_PRESETS", "LIGHTING_PRESETS", "ENVIRONMENT_PRESETS",
    "build_tech_string_from_assistants",
]