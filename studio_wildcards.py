"""Sistema de Wildcards para prompts dinâmicos — compatível com imagem e vídeo."""
import os
import re
import random
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Any
from collections import defaultdict
import gradio as gr


class WildcardManager:
    """Gerenciador de wildcards com suporte a aninhamento, pesos e variáveis."""
    
    def __init__(self, wildcards_dir: Optional[str] = None):
        self.wildcards_dir = Path(wildcards_dir) if wildcards_dir else Path(__file__).parent / "wildcards"
        self.wildcards_dir.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, List[str]] = {}
        self._weights_cache: Dict[str, List[float]] = {}
        self._variables: Dict[str, str] = {}
        self.load_all()
    
    def load_all(self) -> int:
        """Carrega todos os arquivos .txt e .csv da pasta wildcards."""
        count = 0
        for ext in (".txt", ".csv"):
            for file in self.wildcards_dir.rglob(f"*{ext}"):
                name = file.relative_to(self.wildcards_dir).with_suffix("").as_posix()
                self._load_file(file, name)
                count += 1
        return count
    
    def _load_file(self, file: Path, name: str):
        """Carrega um arquivo de wildcard suportando pesos (item::peso) e comentários."""
        items = []
        weights = []
        try:
            content = file.read_text(encoding="utf-8-sig")
            for line in content.splitlines():
                line = line.strip()
                if not line or line.startswith("#") or line.startswith("//"):
                    continue
                # Suporte a peso: "item::2.5" ou "item, 2.5" (CSV)
                if "::" in line:
                    item, weight_str = line.rsplit("::", 1)
                    try:
                        weight = float(weight_str.strip())
                    except ValueError:
                        weight = 1.0
                elif line.count(",") == 1 and file.suffix == ".csv":
                    parts = line.split(",", 1)
                    item = parts[0].strip()
                    try:
                        weight = float(parts[1].strip())
                    except ValueError:
                        weight = 1.0
                else:
                    item = line
                    weight = 1.0
                items.append(item.strip())
                weights.append(weight)
        except Exception as e:
            print(f"[Wildcards] Erro ao carregar {file}: {e}")
            items = []
            weights = []
        
        self._cache[name] = items
        self._weights_cache[name] = weights
    
    def get(self, name: str, default: str = "") -> List[str]:
        """Retorna lista de opções para um wildcard."""
        return self._cache.get(name, [default] if default else [])
    
    def pick(self, name: str, count: int = 1, unique: bool = True) -> List[str]:
        """Seleciona itens aleatórios respeitando pesos com ou sem repetição."""
        items = list(self.get(name))
        if not items or count <= 0:
            return []
        raw_weights = self._weights_cache.get(name, [1.0] * len(items))
        weights = [max(float(w), 1e-6) for w in raw_weights[: len(items)]]
        if len(weights) < len(items):
            weights.extend([1.0] * (len(items) - len(weights)))

        if not unique:
            return random.choices(items, weights=weights, k=count)

        target = min(count, len(items))
        pool_items = list(items)
        pool_weights = list(weights)
        chosen: List[str] = []
        for _ in range(target):
            idx = random.choices(range(len(pool_items)), weights=pool_weights, k=1)[0]
            chosen.append(pool_items.pop(idx))
            pool_weights.pop(idx)
        return chosen
    
    def pick_one(self, name: str) -> str:
        """Seleciona um único item."""
        picked = self.pick(name, 1)
        return picked[0] if picked else ""
    
    def exists(self, name: str) -> bool:
        return name in self._cache
    
    def list_all(self) -> List[str]:
        return sorted(self._cache.keys())
    
    def set_variable(self, name: str, value: str):
        """Define variável para uso em prompts: {var:name}"""
        self._variables[name] = value
    
    def get_variable(self, name: str) -> str:
        return self._variables.get(name, "")
    
    def clear_variables(self):
        self._variables.clear()


# Instância global
WILDCARD_MANAGER = WildcardManager()


# Padrão de wildcard: __name__ ou __name:count__ ou __name:count:unique__
WILDCARD_PATTERN = re.compile(r"__([a-zA-Z0-9_/\-\.]+)(?::(\d+))?(?::(unique|repeat))?__")


def expand_wildcards(
    text: str,
    manager: Optional[WildcardManager] = None,
    max_iterations: int = 10,
) -> str:
    """
    Expande wildcards em um texto.
    Suporta:
    - __wildcard__ → um item aleatório
    - __wildcard:3__ → 3 itens (únicos por padrão)
    - __wildcard:3:repeat__ → 3 itens (podem repetir)
    - __category/wildcard__ → suporte a subpastas
    - {var:name} → variáveis definidas via set_variable
    """
    mgr = manager or WILDCARD_MANAGER
    
    for _ in range(max_iterations):
        matches = list(WILDCARD_PATTERN.finditer(text))
        if not matches:
            break
        
        # Processar da direita para esquerda para não quebrar índices
        for match in reversed(matches):
            full = match.group(0)
            name = match.group(1)
            count_str = match.group(2)
            mode = match.group(3) or "unique"
            
            count = int(count_str) if count_str else 1
            unique = mode == "unique"
            
            picked = mgr.pick(name, count, unique=unique)
            replacement = ", ".join(picked) if picked else ""
            text = text[:match.start()] + replacement + text[match.end():]
        
        # Expandir variáveis {var:name}
        var_pattern = re.compile(r"\{var:([a-zA-Z0-9_]+)\}")
        for var_match in var_pattern.finditer(text):
            var_name = var_match.group(1)
            var_value = mgr.get_variable(var_name)
            text = text.replace(var_match.group(0), var_value)
    
    return text


def expand_wildcards_batch(
    texts: List[str],
    manager: Optional[WildcardManager] = None,
) -> List[str]:
    """Expande wildcards em lote (útil para prompts múltiplos)."""
    return [expand_wildcards(t, manager) for t in texts]


# ============================================================
# WILDCARDS PRÉ-DEFINIDOS PARA VÍDEO/IMAGEM
# ============================================================

DEFAULT_WILDCARDS = {
    # Estilos visuais
    "style/visual": [
        "cinematic", "photorealistic", "anime", "illustration", "concept art",
        "matte painting", "3d render", "octane render", "unreal engine 5",
        "pixel art", "voxel art", "low poly", "isometric", "sketch",
        "watercolor", "oil painting", "charcoal", "ink", "line art",
    ],
    "style/lighting": [
        "natural light", "golden hour", "blue hour", "studio lighting",
        "volumetric lighting", "rim light", "backlight", "silhouette",
        "neon lights", "cyberpunk lighting", "noir lighting", "chiaroscuro",
        "soft lighting", "harsh lighting", "dramatic lighting", "ambient occlusion",
    ],
    "style/camera": [
        "wide angle", "telephoto", "macro", "fisheye", "tilt-shift",
        "depth of field", "bokeh", "sharp focus", "soft focus",
        "dutch angle", "low angle", "high angle", "bird's eye view",
        "worm's eye view", "close-up", "extreme close-up", "medium shot",
        "long shot", "establishing shot",
    ],
    "style/mood": [
        "peaceful", "tense", "mysterious", "joyful", "melancholic",
        "epic", "intimate", "chaotic", "serene", "ominous",
        "nostalgic", "futuristic", "retro", "vintage", "modern",
        "gritty", "clean", "minimalist", "maximalist",
    ],
    
    # Sujeitos - Pessoas
    "subject/person/age": [
        "child", "teenager", "young adult", "adult", "middle-aged", "elderly",
        "20s", "30s", "40s", "50s", "60s", "70s", "80s",
    ],
    "subject/person/gender": [
        "man", "woman", "non-binary", "androgynous",
    ],
    "subject/person/ethnicity": [
        "caucasian", "asian", "african", "latino", "middle eastern",
        "indian", "pacific islander", "mixed race",
    ],
    "subject/person/hair": [
        "long hair", "short hair", "curly hair", "straight hair", "wavy hair",
        "blonde hair", "brown hair", "black hair", "red hair", "white hair",
        "gray hair", "colored hair", "bald", "buzz cut", "ponytail",
        "braids", "dreadlocks", "afro", "bob cut", "pixie cut",
    ],
    "subject/person/eyes": [
        "blue eyes", "brown eyes", "green eyes", "hazel eyes", "gray eyes",
        "heterochromia", "piercing eyes", "kind eyes", "intense eyes",
    ],
    "subject/person/clothing/casual": [
        "t-shirt", "jeans", "hoodie", "sneakers", "flannel shirt",
        "tank top", "shorts", "sandals", "baseball cap", "beanie",
    ],
    "subject/person/clothing/formal": [
        "suit", "tie", "dress shirt", "blazer", "dress shoes",
        "evening gown", "cocktail dress", "tuxedo", "bow tie", "cufflinks",
    ],
    "subject/person/clothing/fantasy": [
        "armor", "robe", "cloak", "crown", "tiara", "cape",
        "leather armor", "plate armor", "chainmail", "wizard robe",
        "priest vestments", "royal garments", "peasant clothes",
    ],
    "subject/person/clothing/scifi": [
        "space suit", "flight suit", "cybernetic armor", "exoskeleton",
        "holographic clothing", "neon jacket", "techwear", "bodysuit",
        "helmet", "visor", "gauntlets",
    ],
    "subject/person/pose": [
        "standing", "sitting", "walking", "running", "jumping",
        "dancing", "reaching", "pointing", "waving", "crossed arms",
        "hands on hips", "leaning", "crouching", "kneeling", "lying down",
        "sleeping", "reading", "working", "eating", "drinking",
    ],
    "subject/person/expression": [
        "smiling", "laughing", "serious", "angry", "sad", "surprised",
        "confused", "thoughtful", "worried", "excited", "bored",
        "determined", "peaceful", "fearful", "disgusted", "neutral",
    ],
    
    # Sujeitos - Animais
    "subject/animal/mammal": [
        "dog", "cat", "horse", "lion", "tiger", "bear", "wolf", "fox",
        "rabbit", "deer", "elephant", "giraffe", "zebra", "monkey",
        "gorilla", "chimpanzee", "panda", "koala", "kangaroo",
        "squirrel", "raccoon", "otter", "seal", "dolphin", "whale",
    ],
    "subject/animal/bird": [
        "eagle", "hawk", "owl", "parrot", "penguin", "swan", "flamingo",
        "peacock", "crow", "raven", "sparrow", "hummingbird", "phoenix",
    ],
    "subject/animal/reptile": [
        "snake", "lizard", "crocodile", "turtle", "dragon", "gecko",
        "chameleon", "iguana", "komodo dragon",
    ],
    "subject/animal/fantasy": [
        "dragon", "unicorn", "phoenix", "griffin", "pegasus", "hydra",
        "cerberus", "chimera", "basilisk", "wyvern", "kirin",
    ],
    
    # Ambientes
    "environment/nature": [
        "forest", "jungle", "mountains", "hills", "valley", "canyon",
        "desert", "beach", "ocean", "lake", "river", "waterfall",
        "cave", "cliff", "meadow", "field", "garden", "park",
        "swamp", "marsh", "tundra", "glacier", "volcano", "island",
    ],
    "environment/urban": [
        "city street", "downtown", "suburb", "alley", "plaza", "park",
        "skyscraper", "bridge", "tunnel", "subway station", "train station",
        "airport", "harbor", "market", "mall", "restaurant", "cafe",
        "library", "museum", "theater", "stadium", "school", "hospital",
    ],
    "environment/interior": [
        "living room", "bedroom", "kitchen", "bathroom", "office",
        "studio", "workshop", "laboratory", "library", "gallery",
        "ballroom", "dungeon", "tavern", "throne room", "spaceship bridge",
        "engine room", "cargo bay", "medical bay", "server room",
    ],
    "environment/fantasy": [
        "enchanted forest", "crystal cave", "floating islands", "magic academy",
        "ancient ruins", "lost city", "fairy ring", "dragon's lair",
        "wizard tower", "elf city", "dwarf fortress", "orc camp",
        "necropolis", "celestial palace", "abyssal trench",
    ],
    "environment/scifi": [
        "space station", "starship", "planet surface", "asteroid base",
        "mars colony", "lunar base", "orbital ring", "dyson sphere",
        "warp gate", "alien world", "terraformed planet", "nebula",
        "black hole", "wormhole", "quantum realm", "cyberpunk city",
        "mega-city", "undercity", "orbital elevator", "space elevator",
    ],
    "environment/weather": [
        "sunny", "cloudy", "overcast", "rainy", "stormy", "thunderstorm",
        "snowy", "blizzard", "foggy", "misty", "hazy", "clear sky",
        "partly cloudy", "drizzle", "downpour", "hail", "sleet",
        "tornado", "hurricane", "sandstorm", "dust storm",
    ],
    "environment/time": [
        "dawn", "sunrise", "morning", "midday", "afternoon", "golden hour",
        "sunset", "dusk", "twilight", "blue hour", "night", "midnight",
        "witching hour", "early morning", "late night",
    ],
    
    # Ações e Movimento (para vídeo)
    "action/movement": [
        "walking", "running", "sprinting", "jogging", "strolling",
        "dancing", "spinning", "twirling", "leaping", "jumping",
        "flying", "floating", "hovering", "gliding", "soaring",
        "swimming", "diving", "surfing", "skiing", "snowboarding",
        "climbing", "crawling", "rolling", "tumbling", "flipping",
        "fighting", "sparring", "training", "meditating", "yoga",
        "stretching", "exercising", "lifting", "pushing", "pulling",
        "carrying", "throwing", "catching", "kicking", "punching",
    ],
    "action/interaction": [
        "talking", "whispering", "shouting", "singing", "laughing",
        "crying", "hugging", "kissing", "handshake", "high five",
        "waving", "pointing", "gesturing", "signing", "writing",
        "typing", "drawing", "painting", "cooking", "eating",
        "drinking", "reading", "studying", "working", "building",
        "repairing", "creating", "destroying", "exploring", "investigating",
    ],
    "action/camera": [
        "camera pans left", "camera pans right", "camera tilts up", "camera tilts down",
        "camera zooms in", "camera zooms out", "camera tracks forward", "camera tracks backward",
        "camera orbits subject", "camera dollies left", "camera dollies right",
        "camera cranes up", "camera cranes down", "handheld shake", "steady cam",
        "drone shot", "aerial view", "fpv drone", "timelapse", "slow motion",
        "speed ramp", "whip pan", "snap zoom", "focus pull", "rack focus",
    ],
    
    # Qualidade e Detalhes
    "quality/positive": [
        "masterpiece", "best quality", "ultra high res", "8k", "4k",
        "highly detailed", "intricate details", "sharp focus", "perfect composition",
        "award winning", "professional", "photorealistic", "hyperrealistic",
        "cinematic lighting", "volumetric lighting", "global illumination",
        "ray tracing", "subsurface scattering", "depth of field", "bokeh",
    ],
    "quality/negative": [
        "low quality", "worst quality", "bad quality", "blurry", "out of focus",
        "pixelated", "jpeg artifacts", "compression artifacts", "noise", "grain",
        "oversaturated", "underexposed", "overexposed", "bad anatomy", "deformed",
        "mutated", "extra limbs", "missing limbs", "fused fingers", "too many fingers",
        "watermark", "text", "signature", "username", "logo", "banner",
        "cropped", "cut off", "frame", "border", "letterbox", "pillarbox",
    ],
    
    # Artistas e Referências
    "artist/painters": [
        "leonardo da vinci", "michelangelo", "raphael", "rembrandt", "vermeer",
        "van gogh", "monet", "picasso", "dali", "magritte", "warhol",
        "pollock", "rothko", "kandinsky", "mondrian", "klimt", "schiele",
    ],
    "artist/photographers": [
        "ansel adams", "annie leibovitz", "steve mccurry", "henri cartier-bresson",
        "dorothea lange", "robert capa", "diane arbus", "richard avedon",
        "irving penn", "helmut newton", "peter lindbergh", "mario testino",
    ],
    "artist/digital": [
        "greg rutkowski", "alphonse mucha", "artgerm", "wlop", "sakimichan",
        "rossdraws", "loish", "stanley artgerm lau", "ilya kuvshinov",
        "kemono jihen", "makoto shinkai", "studio ghibli", "makoto shinkai style",
    ],
    
    # Composição
    "composition": [
        "rule of thirds", "golden ratio", "centered composition", "symmetrical",
        "asymmetrical", "leading lines", "framing", "negative space",
        "fill the frame", "minimalist", "busy", "cluttered", "clean",
        "dynamic angle", "static angle", "perspective", "forced perspective",
    ],
    
    # Cores
    "color/palette": [
        "monochromatic", "complementary", "analogous", "triadic", "tetradic",
        "warm colors", "cool colors", "earth tones", "pastel", "neon",
        "vibrant", "muted", "desaturated", "black and white", "sepia",
        "cyan and orange", "teal and orange", "red and cyan", "purple and green",
    ],
    "color/dominant": [
        "red", "orange", "yellow", "green", "blue", "purple", "pink",
        "brown", "gray", "white", "black", "gold", "silver", "bronze",
        "crimson", "scarlet", "vermillion", "amber", "chartreuse",
        "turquoise", "teal", "indigo", "violet", "magenta", "rose",
    ],
}


def create_default_wildcards(wildcards_dir: Optional[str] = None):
    """Cria estrutura padrão de wildcards se não existir."""
    base = Path(wildcards_dir) if wildcards_dir else Path(__file__).parent / "wildcards"
    base.mkdir(parents=True, exist_ok=True)
    
    created = 0
    for name, items in DEFAULT_WILDCARDS.items():
        file = base / f"{name}.txt"
        if not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text("\n".join(items), encoding="utf-8")
            created += 1
    return created


# ============================================================
# GRADIO UI COMPONENTS
# ============================================================

def build_wildcard_browser(manager: WildcardManager = WILDCARD_MANAGER):
    """Constrói UI para navegar e testar wildcards."""
    with gr.Accordion("🎲 Wildcards Browser", open=False):
        gr.Markdown("""
        **Sintaxe:** `__nome__` = 1 item | `__nome:3__` = 3 itens únicos | `__nome:3:repeat__` = 3 itens (podem repetir)
        
        **Variáveis:** `{var:nome}` — defina via `set_variable("nome", "valor")`
        """)
        with gr.Row():
            wildcard_search = gr.Textbox(label="Buscar wildcard", placeholder="ex: subject/person/pose")
            refresh_wc = gr.Button("🔄 Recarregar", size="sm")
        wildcard_list = gr.Dropdown(
            choices=manager.list_all(),
            label="Wildcards disponíveis",
            interactive=True,
            allow_custom_value=True,
        )
        with gr.Row():
            test_count = gr.Slider(1, 10, value=3, step=1, label="Quantidade")
            test_mode = gr.Radio(["unique", "repeat"], value="unique", label="Modo", scale=0)
        test_btn = gr.Button("Testar Expansão", variant="primary")
        test_output = gr.Textbox(label="Resultado", lines=3)
        preview_output = gr.Textbox(label="Preview formatado", lines=5)
        
        def on_test(name, count, mode):
            picked = manager.pick(name, count, unique=(mode == "unique"))
            return ", ".join(picked), f"__{name}:{count}:{mode}__ → " + ", ".join(picked)
        
        def on_refresh():
            manager.load_all()
            return gr.update(choices=manager.list_all(), value=None)

        def on_filter(q: str):
            term = (q or "").strip().lower()
            all_wc = manager.list_all()
            filtered = [w for w in all_wc if term in w.lower()] if term else all_wc
            return gr.update(choices=filtered, value=filtered[0] if filtered else None)

        test_btn.click(on_test, [wildcard_list, test_count, test_mode], [test_output, preview_output], queue=False)
        refresh_wc.click(on_refresh, outputs=wildcard_list, queue=False)
        wildcard_search.input(on_filter, wildcard_search, wildcard_list, queue=False)
    
    return wildcard_list, test_btn, test_output


def insert_wildcard_buttons(target_textbox: gr.Textbox, manager: WildcardManager = WILDCARD_MANAGER):
    """Adiciona botões rápidos para inserir wildcards comuns no prompt atual do usuário."""
    common_categories = [
        ("👤 Pessoa", "subject/person/"),
        ("🏞️ Ambiente", "environment/"),
        ("🎬 Ação", "action/"),
        ("🎨 Estilo", "style/"),
        ("✨ Qualidade", "quality/"),
        ("🌈 Cor", "color/"),
    ]

    dropdowns = []
    with gr.Row():
        for label, prefix in common_categories:
            choices = [w for w in manager.list_all() if w.startswith(prefix)]
            if not choices:
                continue
            btn = gr.Button(label, size="sm", min_width=80)
            dropdowns.append((btn, choices, label))

    created_dds = []
    for btn, choices, label in dropdowns:
        dd = gr.Dropdown(choices=choices, value=None, label=f"Inserir {label}", interactive=True, visible=False)
        created_dds.append((btn, dd))

    for idx, (btn, dd) in enumerate(created_dds):
        def _toggle(active_idx=idx):
            return [gr.update(visible=(j == active_idx), value=None) for j in range(len(created_dds))]

        btn.click(_toggle, outputs=[d for _, d in created_dds], queue=False)

        def _insert(wc: Optional[str], current_text: Optional[str]):
            if not wc:
                return gr.update(), gr.update()
            base = (current_text or "").rstrip()
            sep = ", " if base and not base.endswith((",", " ")) else (" " if base else "")
            updated = f"{base}{sep}__{wc}__"
            return gr.update(value=None, visible=False), updated

        dd.input(_insert, [dd, target_textbox], [dd, target_textbox], queue=False)


# ============================================================
# INTEGRAÇÃO COM PROMPT STRUCTURED (Imagem/Vídeo)
# ============================================================

def apply_wildcards_to_prompt_parts(
    parts: Dict[str, str],
    manager: WildcardManager = WILDCARD_MANAGER,
) -> Dict[str, str]:
    """Aplica expansão de wildcards a cada parte do prompt estruturado."""
    expanded = {}
    for key, value in parts.items():
        if value and value.strip():
            expanded[key] = expand_wildcards(value.strip(), manager)
        else:
            expanded[key] = value
    return expanded


# Auto-criar wildcards padrão na importação
create_default_wildcards()