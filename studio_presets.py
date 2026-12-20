"""Presets para geração de imagem (SDXL) — estilos, câmeras, iluminação, ambiente e composição estruturada."""
from typing import Callable, Dict, List, Optional, Tuple, Union

ANATOMY_NEGATIVE_BOOST = (
    "deformed iris, deformed pupils, cross-eyed, asymmetric face, mutated hands, "
    "fused fingers, too many fingers, extra fingers, missing fingers, malformed limbs, "
    "extra arms, extra legs, disfigured body, bad proportions, plastic skin, uncanny valley"
)

# ============================================================
# PRESETS DE PROMPT POSITIVO (Caixa 4 - Detalhes técnicos)
# ============================================================

DEFAULT_POSITIVE_PRESETS: Dict[str, str] = {
    "Vazio (100% Manual)": "",
    "Fotografia Natural (Padrão)": (
        "candid 35mm photograph, 50mm lens, f/2.0, soft natural lighting, "
        "authentic skin texture, sharp focus, realistic colors"
    ),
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
# STYLE PRESETS — (Positivo, Negativo complementar)
# ============================================================

STYLE_PRESETS: Dict[str, Tuple[str, str]] = {
    "Livre (sem estilo extra)": ("", ""),
    "Fotografia Profissional": (
        "professional photography, 8k uhd, dslr, raw photo, highly detailed, sharp focus, authentic skin pores",
        "cartoon, anime, 3d render, illustration, cgi, plastic skin",
    ),
    "Fotografia Realista 35mm": (
        "candid 35mm photograph, raw natural texture, authentic skin pores, high detail, film grain",
        "cartoon, anime, 3d render, illustration, cgi, plastic skin",
    ),
    "Cinematográfico": (
        "cinematic, filmic, movie still, anamorphic lens, color grading, dramatic lighting",
        "cartoon, anime, flat lighting, amateur snapshot",
    ),
    "Retrato Estúdio": (
        "studio portrait, softbox lighting, beauty dish, catchlights, 85mm lens, f/1.8",
        "cartoon, anime, 3d render, oversaturated, artificial skin",
    ),
    "Paisagem Épica": (
        "epic landscape, vast scenery, golden hour, dramatic sky, volumetric clouds",
        "blurry foreground, overexposed sky, flat lighting",
    ),
    "Macro Detalhada": (
        "macro photography, extreme close-up, focus stacking, intricate details",
        "out of focus, motion blur, low detail",
    ),
    "Low Key / Noir": (
        "low key lighting, noir atmosphere, high contrast, rim light, shadows",
        "overexposed, bright pastel, flat lighting",
    ),
    "High Key / Brilhante": (
        "high key lighting, bright, airy, soft shadows, ethereal",
        "underexposed, dark gloomy, muddy shadows",
    ),
    "Neon / Cyberpunk": (
        "neon lights, cyberpunk aesthetic, futuristic city, rain, reflections, volumetric fog",
        "daylight, rustic medieval, flat lighting",
    ),
    "Fantasia Épica": (
        "epic fantasy, magical atmosphere, ethereal lighting, floating particles",
        "modern street, mundane office, amateur photo",
    ),
    "Anime / Ilustração": (
        "masterpiece, best quality, detailed anime illustration, cel shaded, vibrant colors, clean lineart, key visual",
        "3d render, photorealistic, real photo, muddy colors",
    ),
    "Anime / Ilustração 2D": (
        "masterpiece, best quality, detailed anime illustration, clean lineart, vibrant shading, expressive eyes",
        "3d render, photorealistic, real photo, muddy colors",
    ),
    "Animação 3D (Pixar / Cinema)": (
        "stylized 3d animated movie still, soft global illumination, detailed materials, expressive features, subsurface scattering",
        "flat 2d sketch, raw photo, grainy cctv",
    ),
    "Arte Digital": (
        "concept art, digital painting, artstation trending, painterly brushwork, epic composition",
        "amateur sketch, flat vector, stock photo",
    ),
    "Vintage / Analógico": (
        "vintage photography, film grain, analog, kodak portra 400, nostalgic",
        "digital plastic look, oversharpened, cgi",
    ),
    "Produto Comercial": (
        "product photography, commercial, clean background, studio lighting, sharp details",
        "cluttered background, harsh amateur flash, blurry",
    ),
    "Arquitetura": (
        "architectural photography, wide angle, perspective correction, clean lines",
        "tilted horizon, lens distortion, cluttered",
    ),
    "Automotivo": (
        "automotive photography, car showroom, dramatic lighting, reflections, polished paint",
        "warped wheels, deformed bodywork, dull paint",
    ),
    "Moda / Editorial": (
        "fashion editorial, high fashion, vogue style, dramatic pose, avant-garde",
        "amateur snapshot, bad posture, flat light",
    ),
    "Esportivo / Ação": (
        "sports photography, action shot, frozen motion, dynamic angle, motion blur",
        "stiff pose, static composition",
    ),
    "Subaquático": (
        "underwater photography, crystal clear water, caustics, marine life, coral reef",
        "dry land, muddy water, blurry",
    ),
    "Espacial / Sci-Fi": (
        "space art, sci-fi, nebulae, galaxies, planets, stars, cosmic scale",
        "low resolution, flat background",
    ),
    "Terror / Sombrio": (
        "horror atmosphere, dark, ominous, fog, silhouettes, unsettling, volumetric lighting",
        "bright cheerful, cartoon, pastel",
    ),
    "Abstrato / Artístico": (
        "abstract art, non-representational, colors, shapes, forms, fluid simulation",
        "photorealistic portrait, text, watermark",
    ),
}

# ============================================================
# CAMERA PRESETS (Lente / Enquadramento)
# ============================================================

CAMERA_PRESETS: Dict[str, str] = {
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

LIGHTING_PRESETS: Dict[str, str] = {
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

ENVIRONMENT_PRESETS: Dict[str, str] = {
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

FAMILY_QUALITY_PREFIX: Dict[str, Tuple[str, str]] = {
    "Pony": (
        "score_9, score_8_up, score_7_up",
        "score_6, score_5, score_4, worst quality, low quality",
    ),
    "SDXL 1.0": ("", ""),
    "Illustrious": (
        "masterpiece, best quality, very aesthetic, absurdres",
        "lowres, worst quality, bad quality, bad anatomy",
    ),
    "NoobAI": (
        "masterpiece, best quality, newest, absurdres",
        "lowres, worst quality, bad quality, bad anatomy",
    ),
    "FLUX": ("", ""),
    "Krea 2": ("", ""),
    "Qwen Image": ("", ""),
    "Z-Image": ("", ""),
}


def _unpack_style(val: Union[Tuple[str, str], str]) -> Tuple[str, str]:
    if isinstance(val, tuple):
        return val[0], val[1] if len(val) > 1 else ""
    return str(val or ""), ""


def build_tech_string_from_assistants(style_key: str, cam_key: str, light_key: str) -> str:
    parts: List[str] = []
    style_pos, _ = _unpack_style(STYLE_PRESETS.get(style_key, ("", "")))
    cam = CAMERA_PRESETS.get(cam_key, "")
    light = LIGHTING_PRESETS.get(light_key, "")
    for item in (style_pos, cam, light):
        if item and item.strip():
            parts.append(item.strip())
    return ", ".join(parts)


def _dedupe_comma_segments(segments: List[str]) -> str:
    seen = set()
    cleaned: List[str] = []
    for seg in segments:
        if not seg:
            continue
        for token in seg.split(","):
            t = token.strip()
            if not t:
                continue
            key = t.lower()
            if key not in seen:
                seen.add(key)
                cleaned.append(t)
    return ", ".join(cleaned)


def compose_structured_prompt(
    character_text: str,
    scene_action_text: str,
    environment_text: str,
    positive_tech_text: str,
    negative_base: str,
    checkpoint_family: str = "SDXL 1.0",
    lora_triggers: str = "",
    use_lora_triggers: bool = True,
    use_family_tags: bool = True,
    translate_pt_en: bool = True,
    translator_fn: Optional[Callable[[str], str]] = None,
    batch_translator_fn: Optional[Callable[[List[str]], List[str]]] = None,
    style_key: str = "Livre (sem estilo extra)",
    anatomy_boost: bool = True,
    anatomy_boost_text: str = ANATOMY_NEGATIVE_BOOST,
) -> Tuple[str, str]:
    """Combina as 4 caixas separadas + wildcards + triggers + tags de família em um prompt final otimizado."""
    from studio_wildcards import expand_wildcards

    raw_blocks = [
        expand_wildcards((character_text or "").strip()),
        expand_wildcards((scene_action_text or "").strip()),
        expand_wildcards((environment_text or "").strip()),
        expand_wildcards((positive_tech_text or "").strip()),
    ]

    if translate_pt_en:
        if batch_translator_fn is not None:
            translated_blocks = batch_translator_fn(raw_blocks)
        elif translator_fn is not None:
            translated_blocks = [translator_fn(b) if b else "" for b in raw_blocks]
        else:
            translated_blocks = raw_blocks
    else:
        translated_blocks = raw_blocks

    pos_parts: List[str] = []
    neg_parts: List[str] = []

    fam_pos, fam_neg = FAMILY_QUALITY_PREFIX.get(checkpoint_family, ("", ""))
    if use_family_tags and fam_pos:
        pos_parts.append(fam_pos)
    if use_family_tags and fam_neg:
        neg_parts.append(fam_neg)

    if use_lora_triggers and (lora_triggers or "").strip():
        pos_parts.append(lora_triggers.strip())

    for block in translated_blocks:
        if block:
            pos_parts.append(block)

    style_pos, style_neg = _unpack_style(STYLE_PRESETS.get(style_key, ("", "")))
    if style_pos:
        pos_parts.append(style_pos)
    if (negative_base or "").strip():
        neg_parts.append(expand_wildcards(negative_base.strip()))
    if style_neg:
        neg_parts.append(style_neg)
    if anatomy_boost and anatomy_boost_text:
        neg_parts.append(anatomy_boost_text)

    return _dedupe_comma_segments(pos_parts), _dedupe_comma_segments(neg_parts)


__all__ = [
    "ANATOMY_NEGATIVE_BOOST",
    "DEFAULT_POSITIVE_PRESETS",
    "STYLE_PRESETS",
    "CAMERA_PRESETS",
    "LIGHTING_PRESETS",
    "ENVIRONMENT_PRESETS",
    "FAMILY_QUALITY_PREFIX",
    "build_tech_string_from_assistants",
    "compose_structured_prompt",
]
