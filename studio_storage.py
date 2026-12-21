"""Armazenamento: salvamento de imagens/vídeos, ZIP, backup JSON atômico e merge portátil."""
import copy
import csv
import io
import json
import os
import secrets
import tempfile
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

MAX_BYTES = 8 * 1024 * 1024
FORMAT = "dolly-studio-library"
ACCEPTED_FORMATS = {FORMAT, "dolly_studio_v4"}
ACCEPTED_VERSIONS = {"3.1", "3.3", "3.5", "4.0", "5.0", "5.1", "5.2", "5.3", "5.4"}

RECIPE_FIELDS = (
    "ckpt_id lora_id lora_weight quality_profile res_key num_images "
    "character_prompt scene_action_prompt environment_prompt positive_tech_prompt "
    "translate_pt auto_triggers style_assist_key use_edited_final edited_pos_prompt "
    "edited_neg_prompt manual_accel manual_sampler manual_steps manual_cfg seed "
    "negative_base anatomy_boost use_family_tags custom_w custom_h manual_face_fix "
    "face_strength img_format img_quality"
).split()

LEGACY_16_RECIPE_DEFAULTS: Dict[str, Any] = {
    "manual_accel": "none",
    "manual_sampler": "dpmpp_2m_karras",
    "manual_steps": 28,
    "manual_cfg": 5.5,
    "seed": -1,
    "negative_base": "low quality, worst quality, blurry, watermark, text, deformed, bad anatomy, extra limbs",
    "anatomy_boost": True,
    "use_family_tags": True,
    "custom_w": 1024,
    "custom_h": 1024,
    "manual_face_fix": False,
    "face_strength": 0.38,
    "img_format": "PNG",
    "img_quality": 95,
}

MIX_DEFAULTS: Dict[str, Any] = {
    key: value
    for i in (2, 3, 4)
    for key, value in [(f"lora_{i}", "none"), (f"weight_{i}", 0.85), (f"triggers_{i}", True)]
}

RANGES = {
    **{f"weight_{i}": (0.1, 1.5) for i in (2, 3, 4)},
    "lora_weight": (0.1, 1.5),
    "num_images": (1, 16),
    "manual_steps": (4, 50),
    "manual_cfg": (0, 12),
    "seed": (-1, 2**53 - 1),
    "custom_w": (512, 1536),
    "custom_h": (512, 1536),
    "face_strength": (0.20, 0.60),
    "img_quality": (70, 100),
}
FLAGS = {
    *(f"triggers_{i}" for i in (2, 3, 4)),
    "auto_triggers",
    "use_edited_final",
    "anatomy_boost",
    "use_family_tags",
    "manual_face_fix",
}


def atomic_write(path: Union[str, Path], raw: bytes):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        tmp.write_bytes(raw)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def _normalize_legacy_recipe(recipe: Dict[str, Any]) -> Dict[str, Any]:
    norm = dict(recipe)
    if "res_choice" in norm and "res_key" not in norm:
        norm["res_key"] = norm.pop("res_choice")
    if "style_assist" in norm and "style_assist_key" not in norm:
        norm["style_assist_key"] = norm.pop("style_assist")
    for k, default_val in LEGACY_16_RECIPE_DEFAULTS.items():
        norm.setdefault(k, default_val)
    return norm


def validate(data: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("Estrutura de biblioteca inválida.")
    ver = str(data.get("version", ""))
    if ver not in ACCEPTED_VERSIONS:
        raise ValueError(f"Versão de backup não suportada: {ver or 'ausente'}.")
    if ver != "3.1" and data.get("format") not in ACCEPTED_FORMATS:
        raise ValueError(f"Formato incompatível: {data.get('format')} (esperado {FORMAT}).")

    for key in ("checkpoints", "loras"):
        if not isinstance(data.get(key), list):
            raise ValueError(f"Lista ausente ou inválida em {key}.")
        seen = {"none"}
        for row in data[key]:
            if (
                not isinstance(row, dict)
                or any(not isinstance(row.get(k), str) or not row[k].strip() for k in ("id", "source"))
                or row["id"] in seen
            ):
                raise ValueError(f"Cadastro inválido ou ID repetido em {key}.")
            seen.add(row["id"])
            if key == "loras" and not 0.05 <= float(row.get("default_weight", 0.85)) <= 1.5:
                raise ValueError("Peso do LoRA fora do intervalo 0.05 a 1.50.")

    presets = data.get("positive_presets")
    if not isinstance(presets, dict) or not all(isinstance(v, str) for v in presets.values()):
        raise ValueError("Lista de presets inválida.")

    videos = data.get("video_loras", {})
    if not isinstance(videos, dict):
        raise ValueError("Biblioteca de vídeos inválida.")
    for name, item in videos.items():
        if not (
            isinstance(name, str)
            and name.strip()
            and isinstance(item, dict)
            and item.get("type") in ("video", "both")
            and isinstance(item.get("model"), str)
            and item.get("mode") in ("Texto", "Imagem", "Ambos")
        ):
            raise ValueError("Cadastro de LoRA de vídeo inválido.")
        sha = item.get("sha", "")
        src = item.get("source", "")
        valid_sha = isinstance(sha, str) and len(sha) == 64 and all(c in "0123456789abcdef" for c in sha)
        valid_src = isinstance(src, str) and bool(src.strip())
        if not (valid_sha or valid_src):
            raise ValueError(f"LoRA de vídeo '{name}' precisa de hash SHA-256 ou URL/caminho de origem.")
        if "default_weight" in item and not 0.05 <= float(item["default_weight"]) <= 1.5:
            raise ValueError("Peso padrão do LoRA de vídeo fora do intervalo 0.05 a 1.50.")

    recipes = data.get("recipes", {})
    if not isinstance(recipes, dict):
        raise ValueError("Configurações inválidas.")
    valid_sets = (set(RECIPE_FIELDS), set(RECIPE_FIELDS) | set(MIX_DEFAULTS))
    for name, raw_recipe in list(recipes.items()):
        if not isinstance(name, str) or not name.strip() or not isinstance(raw_recipe, dict):
            raise ValueError("Configuração incompleta.")
        recipe = _normalize_legacy_recipe(raw_recipe)
        recipes[name] = recipe
        if set(recipe) not in valid_sets:
            raise ValueError("Configuração incompleta.")
        for field, v in recipe.items():
            if field in RANGES:
                low, high = RANGES[field]
                ok = type(v) in (float, int) and low <= v <= high
                if ok and not field.startswith("weight_") and field not in ("lora_weight", "manual_cfg", "face_strength"):
                    ok = int(v) == v
            elif field in FLAGS:
                ok = isinstance(v, bool)
            else:
                ok = isinstance(v, str)
            if not ok:
                raise ValueError(f"Valor inválido em {name} / {field}.")
    return data


def encode(data: Dict[str, Any]) -> bytes:
    validated = validate(copy.deepcopy(data))
    validated["format"] = FORMAT
    raw = json.dumps(validated, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False).encode("utf-8")
    if len(raw) > MAX_BYTES:
        raise ValueError("Biblioteca maior que 8 MB.")
    return raw


def read_backup(path: Union[str, Path]) -> Dict[str, Any]:
    target = Path(path)
    if target.suffix.lower() == ".zip":
        with zipfile.ZipFile(target, "r") as z:
            files = [i for i in z.infolist() if i.filename == "studio_library.json"]
            if not files:
                files = [i for i in z.infolist() if i.filename.endswith(".json")]
            if len(files) != 1 or files[0].file_size > MAX_BYTES:
                raise ValueError("Use o ZIP da biblioteca com studio_library.json (até 8 MB).")
            raw = z.read(files[0])
    else:
        if target.stat().st_size > MAX_BYTES:
            raise ValueError("Backup maior que 8 MB.")
        raw = target.read_bytes()
    parsed = json.loads(raw.decode("utf-8-sig"))
    if isinstance(parsed, dict) and str(parsed.get("version")) == "3.1":
        parsed.setdefault("video_loras", {})
        parsed.setdefault("recipes", {})
    return validate(parsed)


def write_zip(zip_path: Union[str, Path], data: bytes):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("studio_library.json", data)
    atomic_write(zip_path, buf.getvalue())


def merge(current: Dict[str, Any], incoming: Dict[str, Any]) -> Dict[str, Any]:
    """Conserva itens da sessão, preserva builtins e remapeia referências quando um ID colide."""
    result = copy.deepcopy(current)
    incoming = copy.deepcopy(incoming)
    for key, field in (("checkpoints", "ckpt_id"), ("loras", "lora_id")):
        known = {item["id"]: item for item in result[key]}
        for row in incoming.get(key, []):
            old = row["id"]
            if old in known:
                if known[old] == row or row.get("builtin"):
                    continue
                row["id"] = uuid.uuid4().hex
                for recipe in incoming.get("recipes", {}).values():
                    refs = (field,) if key == "checkpoints" else (field, "lora_2", "lora_3", "lora_4")
                    for ref in refs:
                        if recipe.get(ref) == old:
                            recipe[ref] = row["id"]
            result[key].append(row)
    result.setdefault("video_loras", {})
    result.setdefault("positive_presets", {})
    result.setdefault("recipes", {})
    for key in ("positive_presets", "recipes", "video_loras"):
        for name, value in incoming.get(key, {}).items():
            choice = name
            i = 2
            while choice in result[key] and result[key][choice] != value:
                choice = f"{name} ({i})"
                i += 1
            result[key][choice] = value
    return result


def _load_csv_rows(csv_path: Path) -> List[Dict[str, Any]]:
    if not csv_path.exists():
        return []
    try:
        with csv_path.open(newline="", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def save_output_image(
    img,
    output_dir: str,
    prefix: str,
    seed: int,
    img_format: str,
    img_quality: int,
    meta: Dict[str, Any],
) -> str:
    """Salva imagem + JSON metadata + atualiza CSV histórico."""
    from studio_core import ui_log

    ext = {"PNG": "png", "JPEG": "jpg", "JPG": "jpg", "WEBP": "webp"}.get(
        (img_format or "PNG").upper(), "png"
    )
    fname = f"{prefix}_{seed}.{ext}"
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / fname

    save_img = img.convert("RGB") if ext == "jpg" else img
    if ext == "png":
        save_img.save(path, format="PNG")
    elif ext == "jpg":
        save_img.save(path, format="JPEG", quality=int(img_quality), optimize=True)
    else:
        save_img.save(path, format="WEBP", quality=int(img_quality))

    meta_copy = dict(
        meta,
        media_type="image",
        arquivo=fname,
        seed=seed,
        data_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    meta_path = path.with_suffix(".json")
    meta_path.write_text(json.dumps(meta_copy, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = out_dir / "historico.csv"
    existing_rows = _load_csv_rows(csv_path)
    flat_meta = {
        k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v)
        for k, v in meta_copy.items()
    }
    fieldnames = list(dict.fromkeys([*(k for r in existing_rows for k in r), *flat_meta.keys()]))
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(existing_rows + [flat_meta])

    ui_log(f"Salvo: {fname} ({path.stat().st_size / 1024:.0f} KB)")
    return str(path)


def save_output_video(
    frames,
    output_dir: str,
    prefix: str,
    seed: int,
    fps: int,
    meta: Dict[str, Any],
) -> str:
    """Salva vídeo (frames PIL) + JSON metadata + atualiza CSV."""
    from diffusers.utils import export_to_video
    from studio_core import ui_log

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"{prefix}_{secrets.token_hex(5)}"
    video_path = export_to_video(frames, str(stem.with_suffix(".mp4")), fps=fps, quality=8)

    meta_copy = dict(
        meta,
        media_type="video",
        arquivo=Path(video_path).name,
        seed=seed,
        data_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    meta_path = Path(video_path).with_suffix(".json")
    meta_path.write_text(json.dumps(meta_copy, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = out_dir / "historico_video.csv"
    existing_rows = _load_csv_rows(csv_path)
    flat_meta = {
        k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v)
        for k, v in meta_copy.items()
    }
    fieldnames = list(dict.fromkeys([*(k for r in existing_rows for k in r), *flat_meta.keys()]))
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(existing_rows + [flat_meta])

    ui_log(f"Vídeo salvo: {Path(video_path).name}")
    return str(video_path)


def create_batch_zip(paths: List[str], output_dir: str, prefix: str = "lote_imagens") -> Optional[str]:
    """Cria ZIP com arquivos válidos + metadados JSON associados."""
    valid = [Path(p) for p in (paths or []) if p and Path(p).exists()]
    if not valid:
        return None
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"{prefix}_{int(time.time())}_{secrets.token_hex(4)}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in valid:
            z.write(path, path.name)
            json_path = path.with_suffix(".json")
            if json_path.exists():
                z.write(json_path, json_path.name)
    return str(zip_path)
