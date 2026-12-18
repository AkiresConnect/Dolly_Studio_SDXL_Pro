"""Biblioteca persistente unificada — Checkpoints, LoRAs (Imagem + Vídeo), Presets, Recipes, Backup."""
import json
import os
import re
import time
import copy
from pathlib import Path
import uuid
from html import escape
from typing import Any, Dict, List, Optional, Tuple

from studio_storage import (FORMAT, RECIPE_FIELDS, MIX_DEFAULTS, atomic_write, encode,
                            merge, read_backup, validate, write_zip)
from studio_core import (
    CACHE_DIR, DEFAULT_OUTPUT_DIR, DRIVE_OUTPUT_DIR, LORA_CACHE_DIR,
    download_with_curl, infer_sdxl_family, inspect_safetensors_file, ui_log,
)
from studio_presets import DEFAULT_POSITIVE_PRESETS


LOCAL_LIBRARY_FILE = os.path.join(DEFAULT_OUTPUT_DIR, "studio_library.json")
LOCAL_BACKUP_ZIP = os.path.join(DEFAULT_OUTPUT_DIR, "dolly_biblioteca_backup.zip")
DRIVE_LIBRARY_FILE = os.path.join(DRIVE_OUTPUT_DIR, "studio_library.json")

BUILTIN_CHECKPOINTS: List[Dict[str, Any]] = [
    {"id": "juggernaut_v9", "name": "Juggernaut XL v9 (Fotorrealismo versátil)",
     "source": "RunDiffusion/Juggernaut-XL-v9", "family": "SDXL 1.0",
     "notes": "Padrão equilibrado para fotos, pessoas e cenas gerais.", "builtin": True},
    {"id": "realvis_v4", "name": "RealVisXL v4.0 (Retratos / realismo extremo)",
     "source": "SG161222/RealVisXL_V4.0", "family": "SDXL 1.0",
     "notes": "Pele natural e fotografia realista pura.", "builtin": True},
    {"id": "animagine_31", "name": "Animagine XL 3.1 (Anime / Ilustração)",
     "source": "cagliostrolab/animagine-xl-3.1", "family": "SDXL 1.0",
     "notes": "Ótimo para anime e personagens estilizados.", "builtin": True},
]

CHECKPOINT_FAMILIES = ["SDXL 1.0", "Illustrious", "NoobAI", "Pony"]
LORA_FAMILY_CHOICES = ["Auto (detectar do arquivo)", "SDXL 1.0", "Illustrious", "NoobAI", "Pony", "Não identificada"]


def _slugify(text: str, prefix: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "").strip().lower()).strip("_")
    return f"{prefix}_{clean[:28]}_{uuid.uuid4().hex[:12]}"


def evaluate_compatibility(ckpt_family: str, lora_family: str, lora_name: str = "") -> Tuple[str, str]:
    if not lora_name:
        return "neutral", f"**Compatibilidade:** Nenhum LoRA ativo — Checkpoint **`[{ckpt_family}]`**."
    lf, cf = (lora_family or "Não identificada").strip(), (ckpt_family or "SDXL 1.0").strip()
    if lf in ("Não identificada", "Auto (detectar do arquivo)", ""):
        return "info", f"**Compatibilidade:** ℹ️ Família do LoRA **{lora_name}** não identificada (Checkpoint: **`[{cf}]`**)."
    if cf == lf:
        return "ideal", f"**Compatibilidade:** 🟢 **IDEAL** — Checkpoint **`[{cf}]`** + LoRA **{lora_name} `[{lf}]`**."
    if {cf, lf} == {"Illustrious", "NoobAI"}:
        return "ideal", f"**Compatibilidade:** 🟢 **ALTA** — Checkpoint **`[{cf}]`** + LoRA **{lora_name} `[{lf}]`** (mesma linhagem)."
    return "partial", f"**Compatibilidade:** 🟡 **FAMÍLIAS CRUZADAS** — Checkpoint **`[{cf}]`** + LoRA **{lora_name} `[{lf}]`**. Teste com checkpoint **`{lf}`**."


class StudioLibrary:
    """Biblioteca persistente: Checkpoints, LoRAs (Imagem + Vídeo), Presets, Recipes, Backup ZIP."""
    
    def __init__(self, storage_path: str = LOCAL_LIBRARY_FILE, backup_zip_path: str = LOCAL_BACKUP_ZIP):
        self.storage_path = storage_path
        self.backup_zip_path = backup_zip_path
        self.checkpoints: List[Dict[str, Any]] = []
        self.loras: List[Dict[str, Any]] = []
        self.positive_presets: Dict[str, str] = {}
        self.video_loras: Dict[str, Dict] = {}  # LoRAs de vídeo
        self.recipes: Dict[str, Dict] = {}
        self._load_or_init()
    
    def _default_data(self) -> Dict[str, Any]:
        return {"version": 5.1, "format": FORMAT, "recipes": {},
                "checkpoints": [dict(c) for c in BUILTIN_CHECKPOINTS],
                "loras": [], "video_loras": {}, "positive_presets": dict(DEFAULT_POSITIVE_PRESETS)}
    
    def _load_or_init(self):
        self.sync_status = "Biblioteca local. Baixe o ZIP antes de encerrar o Colab."
        self.drive_path = DRIVE_LIBRARY_FILE if (self.storage_path == LOCAL_LIBRARY_FILE and os.path.isdir(os.path.dirname(DRIVE_OUTPUT_DIR))) else None
        self.protected = set()
        valid = []
        for path in (self.storage_path, self.drive_path):
            if path and os.path.exists(path):
                try:
                    data = read_backup(path)
                    valid.append((os.path.getmtime(path), data))
                except Exception as exc:
                    self.protected.add(path)
                    ui_log(f"Biblioteca preservada em {path}: {exc}", "WARNING")
        chosen = max(valid, key=lambda x: x[0])[1] if valid else self._default_data()
        self._apply_loaded_data(chosen)
        self._committed = copy.deepcopy(self.payload())
        if self.drive_path:
            self.sync_status = "Drive montado. Alterações gravadas no Drive."
        if self.protected:
            self.sync_status = "Arquivo inválido preservado. Use o ZIP para guardar alterações."
        if len(valid) == 2 and valid[0][1] != valid[1][1]:
            self.sync_status = "Cópias diferentes. Aberta a mais recente."
    
    def _apply_loaded_data(self, data: Dict[str, Any]):
        validate(data)
        self.recipes = copy.deepcopy(data.get("recipes", {}))
        self.video_loras = copy.deepcopy(data.get("video_loras", {}))
        
        loaded_ckpts = data.get("checkpoints") or []
        by_id = {c["id"]: dict(c) for c in BUILTIN_CHECKPOINTS}
        for c in loaded_ckpts:
            if isinstance(c, dict) and c.get("id") and c.get("source") and c["id"] not in by_id:
                by_id[c["id"]] = {"id": str(c["id"]), "name": str(c.get("name") or c["id"]),
                                 "source": str(c["source"]), "family": str(c.get("family") or "SDXL 1.0"),
                                 "notes": str(c.get("notes") or ""), "builtin": False}
        self.checkpoints = list(by_id.values())
        
        self.loras = []
        seen = set()
        for lr in data.get("loras") or []:
            if isinstance(lr, dict) and lr.get("id") and lr.get("source") and lr["id"] not in seen:
                seen.add(lr["id"])
                base_hint = str(lr.get("base_hint") or "")
                trigs = str(lr.get("trigger_words") or "")
                fam = str(lr.get("family") or "").strip()
                if not fam or fam == "Não identificada":
                    fam = infer_sdxl_family(base_hint, [t.strip() for t in trigs.split(",") if t.strip()], str(lr.get("name") or ""))
                self.loras.append({"id": str(lr["id"]), "name": str(lr.get("name") or lr["id"]),
                                  "source": str(lr["source"]), "default_weight": float(lr.get("default_weight", 0.85)),
                                  "trigger_words": trigs, "base_hint": base_hint, "family": fam or "Não identificada",
                                  "manual_family": bool(lr.get("manual_family"))})
        
        merged = dict(DEFAULT_POSITIVE_PRESETS)
        for k, v in (data.get("positive_presets") or {}).items():
            if isinstance(k, str) and isinstance(v, str): merged[k] = v
        self.positive_presets = merged
    
    def payload(self) -> Dict:
        return dict(version=5.1, format=FORMAT, checkpoints=self.checkpoints,
                    loras=self.loras, video_loras=self.video_loras,
                    positive_presets=self.positive_presets, recipes=self.recipes)
    
    def save(self):
        self._previous = self._committed
        try:
            raw = encode(self.payload())
            if self.storage_path not in self.protected:
                self._persist(self.storage_path, raw)
        except Exception:
            self._apply_loaded_data(self._committed)
            raise
        self._committed = copy.deepcopy(self.payload())
        if self.drive_path and self.drive_path not in self.protected:
            try:
                self._persist(self.drive_path, raw)
                self.sync_status = "Biblioteca salva no Drive."
            except Exception as exc:
                self.sync_status = f"Falha no Drive. Baixe o ZIP. {exc}"
                ui_log(self.sync_status, "WARNING")
        elif self.protected:
            self.sync_status = "Arquivo inválido preservado. Exporte o ZIP."
    
    def _persist(self, path, raw):
        file = Path(path)
        if file.exists():
            previous = file.read_bytes()
            if previous == raw: return
            if read_backup(file) != self._previous:
                atomic_write(file.with_name(f"anterior_{time.time_ns()}.json"), previous)
            atomic_write(file.with_suffix(".previous.json"), previous)
        atomic_write(path, raw)
    
    def save_recipe(self, name, values):
        name = (name or "").strip()
        if not name: raise ValueError("Digite um nome para a configuração.")
        fields = RECIPE_FIELDS if len(values) == len(RECIPE_FIELDS) else [*RECIPE_FIELDS, *MIX_DEFAULTS]
        recipe = dict(zip(fields, values, strict=True))
        for f, v in recipe.items():
            if v is None: recipe[f] = -1 if f == "seed" else ""
        self.recipes[name] = recipe
        self.save()
    
    # ========== CONSULTAS UI ==========
    
    def get_checkpoint_choices(self) -> List[Tuple[str, str]]:
        return [(c["name"].split(" (")[0] if c.get("builtin") else c["name"], c["id"]) for c in self.checkpoints]
    
    def get_removable_checkpoint_choices(self) -> List[Tuple[str, str]]:
        return [(c["name"], c["id"]) for c in self.checkpoints if not c.get("builtin")]
    
    def get_lora_choices(self) -> List[Tuple[str, str]]:
        choices = [("Nenhum LoRA", "none")]
        for lr in self.loras:
            fam = lr.get("family") or "Não identificada"
            choices.append((f"{lr['name']} [{fam}]", lr["id"]))
        return choices
    
    def get_removable_lora_choices(self) -> List[Tuple[str, str]]:
        return [(f"{lr['name']} [{lr.get('family','?')}]", lr["id"]) for lr in self.loras]
    
    def get_video_lora_choices(self, model_family: str = "", modality: str = "") -> List[Tuple[str, str]]:
        choices = [("Nenhum", "none")]
        for key, row in self.video_loras.items():
            if model_family and row["model"] != model_family: continue
            if modality and row["mode"] not in ("Ambos", modality): continue
            choices.append((f"{key} [{row['mode']}]", key))
        return choices
    
    def get_positive_preset_names(self) -> List[str]:
        return list(self.positive_presets.keys())
    
    def get_checkpoint(self, ckpt_id: str) -> Dict[str, Any]:
        for c in self.checkpoints:
            if c["id"] == ckpt_id: return c
        raise ValueError("Checkpoint indisponível.")
    
    def get_lora(self, lora_id: str) -> Optional[Dict[str, Any]]:
        if not lora_id or lora_id == "none": return None
        for lr in self.loras:
            if lr["id"] == lora_id: return lr
        raise ValueError("LoRA indisponível.")
    
    def get_video_lora(self, lora_id: str) -> Optional[Dict[str, Any]]:
        return self.video_loras.get(lora_id)
    
    def get_compatibility_markdown(self, ckpt_id: str, lora_id: str) -> str:
        ckpt = self.get_checkpoint(ckpt_id)
        lr = self.get_lora(lora_id)
        if not lr: return evaluate_compatibility(ckpt["family"], "", "")[1]
        return evaluate_compatibility(ckpt["family"], lr.get("family", "Não identificada"), lr["name"])[1]
    
    def get_matching_checkpoints_for_family(self, family: str) -> str:
        if not family or family == "Não identificada": return "Indefinido (re-classifique)"
        exact = [c["name"].split(" (")[0] if c.get("builtin") else c["name"] for c in self.checkpoints if c["family"] == family]
        if exact: return ", ".join(exact[:3])
        if family in ("Illustrious", "NoobAI"):
            alt = [c["name"] for c in self.checkpoints if c["family"] in ("Illustrious", "NoobAI")]
            if alt: return ", ".join(alt[:3]) + " (compatível)"
        return f"⚠️ Nenhum Checkpoint {family} cadastrado"
    
    # ========== EDIÇÃO / CADASTRO ==========
    
    def edit_lora(self, lid, name, source, base, family, triggers, weight):
        item = self.get_lora(lid)
        if not item or not name.strip() or not source.strip(): raise ValueError("Escolha um LoRA e informe nome e origem.")
        if family == "Auto (detectar)":
            family = LORA_FAMILY_CHOICES[0]
        if family not in LORA_FAMILY_CHOICES: raise ValueError("Escolha uma família.")
        automatic = family.startswith("Auto")
        if automatic:
            family = infer_sdxl_family(base, triggers.split(","), name)
            if family == "Não identificada" and source.strip() == item["source"] and not item.get("manual_family"):
                family = item["family"]
        item.update(name=name.strip(), source=source.strip(), base_hint=base.strip(),
                    family=family, manual_family=not automatic,
                    trigger_words=triggers.strip(), default_weight=float(weight))
        self.save()
    
    def summary_html(self) -> str:
        rows = []
        for item in self.loras:
            fam = item.get("family", "Não identificada")
            cells = [item["name"], fam, item.get("base_hint") or "—",
                     self.get_matching_checkpoints_for_family(fam), item.get("trigger_words") or "Sem triggers"]
            rows.append("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in cells) + "</tr>")
        
        # Video LoRAs
        vrows = []
        for key, row in self.video_loras.items():
            vrows.append(f"<tr><td>{escape(key)}</td><td>{escape(row['model'])}</td><td>{escape(row['mode'])}</td><td>{escape(row.get('base_hint',''))}</td></tr>")
        
        checkpoints = "".join(f'<li>{escape(c["name"])} · {escape(c["family"])} — {escape(c["source"].split("?")[0])}</li>' for c in self.checkpoints)
        return (f'<section class="matrix-card"><h3>LoRAs Imagem ({len(self.loras)})</h3>'
                '<div class="matrix-scroll"><table><thead><tr><th>LoRA</th><th>Família</th><th>Base</th><th>Checkpoints</th><th>Triggers</th></tr></thead><tbody>'
                + "".join(rows) + '</tbody></table></div>'
                + f'<h3 style="margin-top:14px">LoRAs Vídeo ({len(self.video_loras)})</h3>'
                + '<div class="matrix-scroll"><table><thead><tr><th>LoRA</th><th>Modelo</th><th>Modalidade</th><th>Base Hint</th></tr></thead><tbody>'
                + "".join(vrows) + '</tbody></table></div>'
                + f'<details><summary>Checkpoints ({len(self.checkpoints)})</summary><ul>{checkpoints}</ul></details>'
                + f'<small>{escape(self.sync_status)}</small></section>')
    
    # ========== CADASTRO CHECKPOINT ==========
    
    def add_checkpoint(self, name: str, source: str, family: str = "SDXL 1.0",
                       validate_now: bool = False, civitai_token: str = "", civitai_red_token: str = "") -> Tuple[str, str]:
        src = (source or "").strip()
        if not src: raise ValueError("Informe link ou caminho do Checkpoint.")
        label = (name or "").strip() or os.path.basename(src.split("?")[0]) or "Checkpoint Custom"
        notes = ""
        if validate_now and (src.startswith("http") or src.endswith(".safetensors")):
            local_path = download_with_curl(src, CACHE_DIR, civitai_token=civitai_token, civitai_red_token=civitai_red_token) if src.startswith("http") else src
            info = inspect_safetensors_file(local_path)
            if info["kind"] in ("lora_sdxl", "lora_sd15", "lora_lycoris"):
                raise ValueError(f"Arquivo é LoRA ({info['size_mb']} MB). Cadastre na seção LoRAs.")
            if not info["compatible_sdxl"] and info["kind"] != "unknown":
                raise ValueError(info["summary"])
            notes = info["summary"]
            if family == "SDXL 1.0" and info["family"] in CHECKPOINT_FAMILIES:
                family = info["family"]
        new_id = _slugify(label, "ckpt")
        self.checkpoints.append({"id": new_id, "name": label, "source": src,
                                "family": family if family in CHECKPOINT_FAMILIES else "SDXL 1.0",
                                "notes": notes, "builtin": False})
        self.save()
        msg = f"Checkpoint '{label}' salvo ({family})."
        if notes: msg += f" Validação: {notes}"
        ui_log(msg)
        return new_id, msg
    
    # ========== CADASTRO LORA IMAGEM ==========
    
    def add_lora(self, name: str, source: str, default_weight: float = 0.85,
                 trigger_words: str = "", family_override: str = "Auto (detectar do arquivo)",
                 validate_now: bool = True, civitai_token: str = "", civitai_red_token: str = "") -> Tuple[str, str]:
        src = (source or "").strip()
        if not src: raise ValueError("Informe link ou caminho do LoRA.")
        label = (name or "").strip() or os.path.basename(src.split("?")[0]) or "LoRA Custom"
        trig_final = (trigger_words or "").strip()
        base_hint, detected_family, details = "", "Não identificada", ""
        if validate_now and (src.startswith("http") or src.endswith(".safetensors")):
            local_path = download_with_curl(src, LORA_CACHE_DIR, civitai_token=civitai_token, civitai_red_token=civitai_red_token) if src.startswith("http") else src
            info = inspect_safetensors_file(local_path)
            if info["kind"] in ("checkpoint_sdxl", "checkpoint_sdxl_no_clip", "checkpoint_sd15"):
                raise ValueError(f"Arquivo é Checkpoint ({info['size_mb']} MB). Cadastre em Checkpoints.")
            if not info["compatible_sdxl"] and info["kind"] != "unknown":
                raise ValueError(info["summary"])
            base_hint = info.get("base_model_hint") or ""
            detected_family = info.get("family") or "Não identificada"
            if not trig_final and info.get("trigger_words"):
                trig_final = ", ".join(info["trigger_words"][:5])
            details = info["summary"]
            if base_hint: details += f" | Treinado em: {base_hint}"
            if info.get("trigger_words"): details += f" | Tags: {', '.join(info['trigger_words'][:6])}"
        final_family = family_override if (family_override and not family_override.startswith("Auto")) else detected_family
        if final_family == "Não identificada":
            final_family = infer_sdxl_family(base_hint, [t.strip() for t in trig_final.split(",") if t.strip()], label)
        new_id = _slugify(label, "lora")
        self.loras.append({"id": new_id, "name": label, "source": src,
                          "default_weight": float(default_weight), "trigger_words": trig_final,
                          "base_hint": base_hint, "family": final_family,
                          "manual_family": bool(family_override and not family_override.startswith("Auto"))})
        self.save()
        msg = f"LoRA '{label}' salvo (Família: {final_family} | peso {float(default_weight):.2f})."
        if details: msg += f" {details}"
        ui_log(msg)
        return new_id, msg
    
    # ========== RECLASSIFICAÇÃO ==========
    
    def reclassify_saved_loras(self, civitai_token: str = "", civitai_red_token: str = "") -> str:
        if not self.loras: return "Nenhum LoRA para re-classificar."
        updated, errors = 0, 0
        for lr in self.loras:
            if lr.get("manual_family"): continue
            src = lr.get("source", "")
            try:
                if src.startswith("http"):
                    local_path = download_with_curl(src, LORA_CACHE_DIR, civitai_token=civitai_token, civitai_red_token=civitai_red_token)
                else:
                    local_path = src
                if os.path.isfile(local_path) and local_path.endswith(".safetensors"):
                    info = inspect_safetensors_file(local_path)
                    if info.get("base_model_hint"): lr["base_hint"] = info["base_model_hint"]
                    if info.get("family") and info["family"] != "Não identificada":
                        lr["family"] = info["family"]
                    elif lr.get("family") in ("", "Não identificada"):
                        lr["family"] = infer_sdxl_family(lr.get("base_hint", ""),
                                                         [t.strip() for t in lr.get("trigger_words", "").split(",") if t.strip()],
                                                         lr.get("name", ""))
                    updated += 1
            except Exception as exc:
                errors += 1
                ui_log(f"Falha ao inspecionar LoRA '{lr.get('name')}': {exc}", "WARNING")
        self.save()
        return f"Re-classificação: {updated} analisados" + (f", {errors} falhas" if errors else ".")
    
    # ========== REMOÇÃO ==========
    
    def remove_checkpoint(self, ckpt_id: str) -> str:
        before = len(self.checkpoints)
        self.checkpoints = [c for c in self.checkpoints if c["id"] != ckpt_id or c.get("builtin")]
        if len(self.checkpoints) < before:
            self.save()
            return "Checkpoint removido."
        return "Selecione checkpoint customizado (nativos não removíveis)."
    
    def remove_lora(self, lora_id: str) -> str:
        before = len(self.loras)
        self.loras = [lr for lr in self.loras if lr["id"] != lora_id]
        if len(self.loras) < before:
            self.save()
            return "LoRA removido."
        return "Nenhum LoRA selecionado."
    
    def remove_video_lora(self, lora_id: str) -> str:
        if lora_id in self.video_loras:
            del self.video_loras[lora_id]
            self.save()
            return "LoRA de vídeo removido."
        return "LoRA não encontrado."
    
    # ========== PRESETS ==========
    
    def save_positive_preset(self, preset_name: str, preset_text: str) -> str:
        name = (preset_name or "").strip()
        if not name: raise ValueError("Digite um nome para o Preset.")
        self.positive_presets[name] = (preset_text or "").strip()
        self.save()
        return f"Preset '{name}' salvo."
    
    # ========== BACKUP ==========
    
    def export_backup_zip(self) -> str:
        write_zip(self.backup_zip_path, encode(self.payload()))
        return self.backup_zip_path
    
    def import_backup_file(self, uploaded_path: str) -> str:
        if not uploaded_path or not os.path.exists(uploaded_path):
            raise ValueError("Selecione arquivo .zip ou .json válido.")
        candidate = copy.copy(self)
        candidate._apply_loaded_data(read_backup(uploaded_path))
        combined = merge(self.payload(), candidate.payload())
        encode(combined)
        original = Path(self.drive_path or self.backup_zip_path).with_name(f"antes_importacao_{time.time_ns()}.zip")
        try: write_zip(original, encode(self.payload()))
        except OSError:
            original = Path(self.backup_zip_path).with_name(original.name)
            write_zip(original, encode(self.payload()))
        self._apply_loaded_data(combined)
        self.save()
        return (f"Biblioteca mesclada. {len(self.checkpoints)} modelos, {len(self.loras)} LoRAs imagem, "
                f"{len(self.video_loras)} LoRAs vídeo, {len(self.recipes)} configs. Backup anterior: {original}")


LIBRARY = StudioLibrary()