"""Armazenamento: salvamento de imagens/vídeos, ZIP, backup JSON atômico, merge."""
import json
import os
import zipfile
from pathlib import Path
from typing import Any, Dict, List

FORMAT = "dolly_studio_v4"
RECIPE_FIELDS = ["ckpt_id", "lora_id", "lora_weight", "quality_profile", "res_choice", "num_images",
                  "character_prompt", "scene_action_prompt", "environment_prompt", "positive_tech_prompt",
                  "translate_pt", "auto_triggers", "style_assist", "use_edited_final",
                  "edited_pos_prompt", "edited_neg_prompt"]
MIX_DEFAULTS = {"lora_2": "none", "weight_2": 0.85, "triggers_2": True,
                "lora_3": "none", "weight_3": 0.85, "triggers_3": True,
                "lora_4": "none", "weight_4": 0.85, "triggers_4": True}


def atomic_write(path: Path, data: bytes):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def encode(data: Dict) -> bytes:
    return json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")


def read_backup(path: str) -> Dict:
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path, "r") as z:
            for name in z.namelist():
                if name.endswith(".json"):
                    return json.loads(z.read(name).decode("utf-8"))
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_zip(zip_path: str, data: bytes):
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("studio_library.json", data.decode("utf-8"))


def validate(data: Dict):
    required = ["version", "format", "checkpoints", "loras", "video_loras", "positive_presets", "recipes"]
    for k in required:
        if k not in data: raise ValueError(f"Campo obrigatório ausente: {k}")
    if data["format"] != FORMAT:
        raise ValueError(f"Formato incompatível: {data['format']} (esperado {FORMAT})")


def merge(base: Dict, incoming: Dict) -> Dict:
    """Merge inteligente: preserva builtins, mescla customizados por ID."""
    result = copy.deepcopy(base)
    for key in ("checkpoints", "loras"):
        existing = {item["id"]: item for item in result[key] if not item.get("builtin")}
        for item in incoming.get(key, []):
            if item.get("builtin"): continue
            existing[item["id"]] = item
        # Reconstruir mantendo builtins primeiro
        builtins = [item for item in result[key] if item.get("builtin")]
        result[key] = builtins + list(existing.values())
    # Video LoRAs
    result["video_loras"] = {**result.get("video_loras", {}), **incoming.get("video_loras", {})}
    # Presets e recipes: incoming sobrescreve
    result["positive_presets"] = {**result.get("positive_presets", {}), **incoming.get("positive_presets", {})}
    result["recipes"] = {**result.get("recipes", {}), **incoming.get("recipes", {})}
    return result


def save_output_image(img, output_dir, prefix, seed, img_format, img_quality, meta: Dict) -> str:
    """Salva imagem + JSON metadata + atualiza CSV."""
    from studio_core import ui_log
    import time
    ext = img_format.lower()
    fname = f"{prefix}_seed{seed}.{ext}"
    path = Path(output_dir) / fname
    path.parent.mkdir(parents=True, exist_ok=True)
    
    save_kwargs = {"quality": img_quality} if ext in ("jpg", "jpeg", "webp") else {}
    img.save(path, **save_kwargs)
    
    # JSON
    meta_path = path.with_suffix(".json")
    meta.update(arquivo=fname, seed=seed, data_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    
    # CSV acumulado
    csv_path = Path(output_dir) / "historico.csv"
    fieldnames = list(dict.fromkeys(k for row in _load_csv_rows(csv_path) for k in row))
    fieldnames = list(dict.fromkeys([*fieldnames, *meta.keys()]))
    rows = _load_csv_rows(csv_path) + [meta]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    
    ui_log(f"Salvo: {fname} ({path.stat().st_size/1024:.0f} KB)")
    return str(path)


def _load_csv_rows(csv_path: Path) -> List[Dict]:
    if not csv_path.exists(): return []
    try:
        with csv_path.open(newline="", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def save_output_video(frames, output_dir, prefix, seed, fps, meta: Dict) -> str:
    """Salva vídeo (frames PIL) + JSON metadata + atualiza CSV."""
    from diffusers.utils import export_to_video
    from studio_core import ui_log
    import time, secrets
    stem = Path(output_dir) / f"{prefix}_{secrets.token_hex(5)}"
    video_path = export_to_video(frames, str(stem.with_suffix(".mp4")), fps=fps, quality=8)
    
    meta_path = Path(video_path).with_suffix(".json")
    meta.update(arquivo=Path(video_path).name, seed=seed, data_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    
    # CSV acumulado
    csv_path = Path(output_dir) / "historico_video.csv"
    fieldnames = list(dict.fromkeys(k for row in _load_csv_rows(csv_path) for k in row))
    fieldnames = list(dict.fromkeys([*fieldnames, *meta.keys()]))
    rows = _load_csv_rows(csv_path) + [meta]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    
    ui_log(f"Vídeo salvo: {Path(video_path).name}")
    return str(video_path)


def create_batch_zip(paths: List[str], output_dir: str, prefix: str = "batch") -> Optional[str]:
    """Cria ZIP com arquivos + metadados JSON."""
    import secrets, time
    if not paths: return None
    zip_path = Path(output_dir) / f"{prefix}_{int(time.time())}_{secrets.token_hex(4)}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            path = Path(p)
            if path.exists():
                z.write(path, path.name)
                # Adicionar JSON se existir
                json_path = path.with_suffix(".json")
                if json_path.exists():
                    z.write(json_path, json_path.name)
    return str(zip_path)


# Import csv aqui para evitar dependência circular no topo
import csv
import copy
from typing import Optional