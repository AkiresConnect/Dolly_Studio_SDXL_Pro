"""Formato portátil do catálogo e dos testes de criação. Não depende de CUDA."""
import io
import json
import os
from pathlib import Path
import tempfile
import zipfile

MAX_BYTES = 8 * 1024 * 1024
FORMAT = "dolly-studio-library"
RECIPE_FIELDS = (
    "ckpt_id lora_id lora_weight quality_profile res_key num_images "
    "character_prompt scene_action_prompt environment_prompt positive_tech_prompt "
    "translate_pt auto_triggers style_assist_key use_edited_final edited_pos_prompt "
    "edited_neg_prompt manual_accel manual_sampler manual_steps manual_cfg seed "
    "negative_base anatomy_boost use_family_tags custom_w custom_h manual_face_fix "
    "face_strength img_format img_quality"
).split()

MIX_DEFAULTS = {
    key: value
    for i in (2, 3, 4)
    for key, value in [(f"lora_{i}", "none"), (f"weight_{i}", .85), (f"triggers_{i}", True)]
}

RANGES = {
    **{f"weight_{i}": (.1, 1.5) for i in (2, 3, 4)},
    "lora_weight": (.1, 1.5), "num_images": (1, 16), "manual_steps": (4, 50),
    "manual_cfg": (0, 12), "seed": (-1, 2**53 - 1), "custom_w": (512, 1536),
    "custom_h": (512, 1536), "face_strength": (.20, .60), "img_quality": (70, 100)
}
FLAGS = {*(f"triggers_{i}" for i in (2, 3, 4)), "auto_triggers", "use_edited_final", "anatomy_boost", "use_family_tags", "manual_face_fix"}


def validate(data):
    if not isinstance(data, dict) or str(data.get("version")) not in ("3.1", "3.3", "3.5"):
        raise ValueError("Selecione um backup da biblioteca Dolly 3.1 a 3.5.")
    if str(data["version"]) != "3.1" and data.get("format") != FORMAT:
        raise ValueError("Identificação de biblioteca inválida.")
    for key in ("checkpoints", "loras"):
        if not isinstance(data.get(key), list):
            raise ValueError(f"Lista ausente ou inválida em {key}.")
        seen = {"none"}
        for row in data[key]:
            if not isinstance(row, dict) or any(
                not isinstance(row.get(k), str) or not row[k].strip() for k in ("id", "source")
            ) or row["id"] in seen:
                raise ValueError(f"Cadastro inválido ou ID repetido em {key}.")
            seen.add(row["id"])
            if key == "loras" and not .1 <= float(row.get("default_weight", .85)) <= 1.5:
                raise ValueError("Peso do LoRA fora do intervalo 0,10 a 1,50.")
    presets = data.get("positive_presets")
    if not isinstance(presets, dict) or not all(isinstance(v, str) for v in presets.values()):
        raise ValueError("Lista de presets inválida.")
    recipes = data.get("recipes", {})
    if not isinstance(recipes, dict):
        raise ValueError("Configurações inválidas.")
    for name, recipe in recipes.items():
        if not name.strip() or not isinstance(recipe, dict) or set(recipe) not in (set(RECIPE_FIELDS), set(RECIPE_FIELDS) | set(MIX_DEFAULTS)):
            raise ValueError("Configuração incompleta.")
        for field, v in recipe.items():
            if field in RANGES:
                low, high = RANGES[field]
                valid = type(v) in (float, int) and low <= v <= high
                if valid and not field.startswith("weight_") and field not in ("lora_weight", "manual_cfg", "face_strength"):
                    valid = int(v) == v
            elif field in FLAGS:
                valid = isinstance(v, bool)
            else:
                valid = isinstance(v, str)
            if not valid:
                raise ValueError(f"Valor inválido em {name} / {field}.")
    return data


def read_backup(path):
    if str(path).lower().endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            files = [i for i in z.infolist() if i.filename == "studio_library.json"]
            if len(files) != 1 or files[0].file_size > MAX_BYTES:
                raise ValueError("Use o ZIP da biblioteca com studio_library.json (até 8 MB).")
            raw = z.read(files[0])
    else:
        if Path(path).stat().st_size > MAX_BYTES:
            raise ValueError("Backup maior que 8 MB.")
        raw = Path(path).read_bytes()
    return validate(json.loads(raw.decode("utf-8-sig")))


def encode(data):
    raw = json.dumps(validate(data), ensure_ascii=False, indent=2, allow_nan=False).encode()
    if len(raw) > MAX_BYTES:
        raise ValueError("Biblioteca maior que 8 MB.")
    return raw


def atomic_write(path, raw):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        tmp.write_bytes(raw)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def write_zip(path, raw):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("studio_library.json", raw)
    atomic_write(path, buf.getvalue())


def merge(current, incoming):
    """Conserva os itens da sessão e remapeia referências quando um ID colide."""
    import copy
    import uuid
    result = copy.deepcopy(current)
    incoming = copy.deepcopy(incoming)
    for key, field in (("checkpoints", "ckpt_id"), ("loras", "lora_id")):
        known = {item["id"]: item for item in result[key]}
        for row in incoming[key]:
            old = row["id"]
            if old in known:
                if known[old] == row:
                    continue
                row["id"] = uuid.uuid4().hex
                for recipe in incoming.get("recipes", {}).values():
                    refs = (field,) if key == "checkpoints" else (field, "lora_2", "lora_3", "lora_4")
                    for ref in refs:
                        if recipe.get(ref) == old:
                            recipe[ref] = row["id"]
            result[key].append(row)
    for key in ("positive_presets", "recipes"):
        for name, value in incoming.get(key, {}).items():
            choice = name
            i = 2
            while choice in result[key] and result[key][choice] != value:
                choice = f"{name} ({i})"
                i += 1
            result[key][choice] = value
    return result
