from typing import Callable, Dict, List, Optional, Tuple

STYLE_PRESETS: Dict[str, Tuple[str, str]] = {
    "Livre (sem estilo extra)": ("", ""),
    "Fotografia Realista 35mm": (
        "candid 35mm photograph, raw natural texture, authentic skin pores, high detail, film grain",
        "cartoon, anime, 3d render, illustration, cgi, plastic skin",
    ),
    "Retrato Editorial / Estúdio": (
        "professional editorial portrait photography, ultra sharp focus, authentic details, magazine quality",
        "cartoon, anime, 3d render, oversaturated, artificial skin",
    ),
    "Cinematográfico / Filme": (
        "cinematic film still, anamorphic depth of field, atmospheric color grading, rich shadows, 8k film look",
        "cartoon, anime, flat lighting, amateur snapshot",
    ),
    "Anime / Ilustração 2D": (
        "masterpiece, best quality, detailed anime illustration, clean lineart, vibrant shading, expressive eyes",
        "3d render, photorealistic, real photo, muddy colors",
    ),
    "Animação 3D (Pixar / Cinema)": (
        "stylized 3d animated movie still, soft global illumination, detailed materials, expressive features, subsurface scattering",
        "flat 2d sketch, raw photo, grainy cctv",
    ),
    "Arte Conceitual / Pintura Digital": (
        "detailed digital concept art, painterly brushwork, epic composition, rich atmospheric lighting",
        "amateur sketch, flat vector, stock photo",
    ),
}

CAMERA_PRESETS: Dict[str, str] = {
    "Livre": "",
    "Close-up / Retrato (85mm f/1.8)": "close-up portrait shot, 85mm lens, f/1.8, shallow depth of field, soft bokeh",
    "Plano Médio (50mm f/2.0)": "medium shot from waist up, 50mm lens, f/2.0, natural perspective",
    "Corpo Inteiro (35mm)": "full body shot, 35mm lens, head to toe framing, balanced composition",
    "Grande Angular (24mm)": "wide-angle 24mm lens, expansive perspective, deep environmental context",
    "Ângulo Baixo (Heroico)": "low angle shot looking slightly upward, dramatic presence, 35mm lens",
    "Câmera Espontânea / Documental": "candid off-center framing, handheld camera feel, slight natural motion",
}

LIGHTING_PRESETS: Dict[str, str] = {
    "Livre": "",
    "Luz Natural Diurna": "soft natural daylight, balanced exposure, realistic shadows",
    "Golden Hour (Pôr do Sol)": "warm golden hour sunlight, soft rim light, long gentle shadows",
    "Noite Urbana / Neon": "nighttime ambient light, glowing streetlights, wet reflections, warm amber and cool cyan highlights",
    "Estúdio Dramático": "dramatic studio rim lighting, softbox key light, sculpted shadows, deep contrast",
    "Luz de Janela (Interior)": "soft directional window light, cozy indoor atmosphere, gentle falloff",
}

ENVIRONMENT_PRESETS: Dict[str, str] = {
    "Livre": "",
    "Rua Urbana à Noite Molhada": "rain-slicked city street at night, glowing storefronts, parked cars, wet asphalt reflections",
    "Rua / Centro de Dia": "lively urban street during daytime, modern architecture, trees, natural city background",
    "Estúdio Neutro Limpo": "clean minimalist studio backdrop, subtle gradient background, uncluttered space",
    "Interior Moderno / Quarto": "cozy modern apartment interior, warm decor, natural textures, soft background blur",
    "Natureza / Floresta": "lush green forest trail, dappled sunlight through trees, natural foliage",
    "Praia ao Entardecer": "coastal beach at sunset, gentle ocean waves, warm horizon sky, soft sand",
    "Garagem / Oficina": "automotive garage interior, concrete floor, overhead lights, tools and workshop details",
}

DEFAULT_POSITIVE_PRESETS: Dict[str, str] = {
    "Fotografia Natural (Padrão)": (
        "candid 35mm photograph, 50mm lens, f/2.0, soft natural lighting, "
        "authentic skin texture, sharp focus, realistic colors"
    ),
    "Retrato Close-up Estúdio": (
        "editorial portrait photography, 85mm lens, f/1.8, softbox studio lighting, "
        "shallow depth of field, sharp eyes, authentic details"
    ),
    "Cinematográfico Noturno": (
        "cinematic film still, 35mm anamorphic lens, nighttime streetlights, "
        "wet reflections, rich contrast, atmospheric depth"
    ),
    "Anime / Personagem 2D": (
        "masterpiece, best quality, detailed anime illustration, clean lineart, "
        "dynamic lighting, vibrant colors, sharp focus"
    ),
    "Animação 3D Estilizada": (
        "high-end 3d animated movie still, soft global illumination, "
        "cinematic camera angle, rich materials, clean render"
    ),
    "Vazio (100% Manual)": "",
}

FAMILY_QUALITY_PREFIX: Dict[str, Tuple[str, str]] = {
    "SDXL 1.0": ("", ""),
    "Illustrious": ("masterpiece, best quality, very aesthetic, absurdres", "lowres, worst quality, bad quality, bad anatomy"),
    "NoobAI": ("masterpiece, best quality, newest, absurdres", "lowres, worst quality, bad quality, bad anatomy"),
    "Pony": ("score_9, score_8_up, score_7_up", "score_6, score_5, score_4, worst quality, low quality"),
}


def build_tech_string_from_assistants(style_key: str, camera_key: str, lighting_key: str) -> str:
    parts: List[str] = []
    style_pos, _ = STYLE_PRESETS.get(style_key, ("", ""))
    cam = CAMERA_PRESETS.get(camera_key, "")
    light = LIGHTING_PRESETS.get(lighting_key, "")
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
    anatomy_boost_text: str = "",
) -> Tuple[str, str]:
    """Combina as 4 caixas separadas + triggers + tags de família em um prompt final otimizado para SDXL."""

    raw_blocks = [
        (character_text or "").strip(),
        (scene_action_text or "").strip(),
        (environment_text or "").strip(),
        (positive_tech_text or "").strip(),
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

    style_pos, style_neg = STYLE_PRESETS.get(style_key, ("", ""))
    if style_pos:
        pos_parts.append(style_pos)
    if (negative_base or "").strip():
        neg_parts.append(negative_base.strip())
    if style_neg:
        neg_parts.append(style_neg)
    if anatomy_boost and anatomy_boost_text:
        neg_parts.append(anatomy_boost_text)

    return _dedupe_comma_segments(pos_parts), _dedupe_comma_segments(neg_parts)
