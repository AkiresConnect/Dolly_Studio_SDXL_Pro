import json
import os
import re
import time
import zipfile
from typing import Any, Dict, List, Optional, Tuple

from studio_core import (
    CACHE_DIR,
    DEFAULT_OUTPUT_DIR,
    DRIVE_OUTPUT_DIR,
    LORA_CACHE_DIR,
    download_with_curl,
    infer_sdxl_family,
    inspect_safetensors_file,
    ui_log,
)
from studio_presets import DEFAULT_POSITIVE_PRESETS

LOCAL_LIBRARY_FILE = os.path.join(DEFAULT_OUTPUT_DIR, "studio_library.json")
LOCAL_BACKUP_ZIP = os.path.join(DEFAULT_OUTPUT_DIR, "dolly_biblioteca_backup.zip")
DRIVE_LIBRARY_FILE = os.path.join(DRIVE_OUTPUT_DIR, "studio_library.json")

BUILTIN_CHECKPOINTS: List[Dict[str, Any]] = [
    {
        "id": "juggernaut_v9",
        "name": "Juggernaut XL v9 (Fotorrealismo versátil)",
        "source": "RunDiffusion/Juggernaut-XL-v9",
        "family": "SDXL 1.0",
        "notes": "Padrão equilibrado para fotos, pessoas e cenas gerais.",
        "builtin": True,
    },
    {
        "id": "realvis_v4",
        "name": "RealVisXL v4.0 (Retratos / realismo extremo)",
        "source": "SG161222/RealVisXL_V4.0",
        "family": "SDXL 1.0",
        "notes": "Pele natural e fotografia realista pura.",
        "builtin": True,
    },
    {
        "id": "animagine_31",
        "name": "Animagine XL 3.1 (Anime / Ilustração)",
        "source": "cagliostrolab/animagine-xl-3.1",
        "family": "SDXL 1.0",
        "notes": "Ótimo para anime e personagens estilizados.",
        "builtin": True,
    },
]

CHECKPOINT_FAMILIES = ["SDXL 1.0", "Illustrious", "NoobAI", "Pony"]
LORA_FAMILY_CHOICES = ["Auto (detectar do arquivo)", "SDXL 1.0", "Illustrious", "NoobAI", "Pony", "Não identificada"]


def _slugify(text: str, prefix: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "").strip().lower()).strip("_")
    return f"{prefix}_{clean[:28]}_{int(time.time()) % 10000}" if clean else f"{prefix}_{int(time.time())}"


def evaluate_compatibility(ckpt_family: str, lora_family: str, lora_name: str = "") -> Tuple[str, str]:
    """Retorna (nivel, mensagem_markdown) comparando familia do Checkpoint x LoRA."""
    if not lora_name:
        return "neutral", f"**Compatibilidade:** Nenhum LoRA ativo — usando apenas o Checkpoint **`[{ckpt_family}]`**."

    lf = (lora_family or "Não identificada").strip()
    cf = (ckpt_family or "SDXL 1.0").strip()

    if lf in ("Não identificada", "Auto (detectar do arquivo)", ""):
        return (
            "info",
            f"**Compatibilidade:** ℹ️ Família do LoRA **{lora_name}** ainda não identificada "
            f"(Checkpoint ativo: **`[{cf}]`**). Clique em **Re-classificar LoRAs** na Aba 5 para detectar automaticamente.",
        )

    if cf == lf:
        return (
            "ideal",
            f"**Compatibilidade:** 🟢 **IDEAL** — Checkpoint **`[{cf}]`** + LoRA **{lora_name} `[{lf}]`** (mesma família).",
        )

    if {cf, lf} == {"Illustrious", "NoobAI"}:
        return (
            "ideal",
            f"**Compatibilidade:** 🟢 **ALTA** — Checkpoint **`[{cf}]`** + LoRA **{lora_name} `[{lf}]`** "
            "(Illustrious e NoobAI compartilham a mesma linhagem).",
        )

    return (
        "partial",
        f"**Compatibilidade:** 🟡 **FAMÍLIAS CRUZADAS** — Checkpoint **`[{cf}]`** + LoRA **{lora_name} `[{lf}]`**. "
        f"Vai carregar sem erro, mas o traço/fidelidade melhora bastante usando um Checkpoint **`{lf}`**.",
    )


class StudioLibrary:
    """Biblioteca persistente de Checkpoints, LoRAs (com familia) e Presets + Backup ZIP portatil."""

    def __init__(self, storage_path: str = LOCAL_LIBRARY_FILE, backup_zip_path: str = LOCAL_BACKUP_ZIP):
        self.storage_path = storage_path
        self.backup_zip_path = backup_zip_path
        self.checkpoints: List[Dict[str, Any]] = []
        self.loras: List[Dict[str, Any]] = []
        self.positive_presets: Dict[str, str] = {}
        self._load_or_init()

    def _default_data(self) -> Dict[str, Any]:
        return {
            "version": 3.1,
            "checkpoints": [dict(c) for c in BUILTIN_CHECKPOINTS],
            "loras": [],
            "positive_presets": dict(DEFAULT_POSITIVE_PRESETS),
        }

    def _load_or_init(self):
        path_to_read = self.storage_path
        if not os.path.exists(path_to_read) and os.path.exists(DRIVE_LIBRARY_FILE):
            path_to_read = DRIVE_LIBRARY_FILE

        if os.path.exists(path_to_read):
            try:
                with open(path_to_read, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self._apply_loaded_data(data)
                self._write_backup_zip()
                return
            except Exception as exc:
                ui_log(f"Erro ao ler biblioteca ({exc}); iniciando padrão.", "WARNING")

        self._apply_loaded_data(self._default_data())
        self.save()

    def _apply_loaded_data(self, data: Dict[str, Any]):
        loaded_ckpts = data.get("checkpoints") or []
        by_id = {c["id"]: dict(c) for c in BUILTIN_CHECKPOINTS}
        for c in loaded_ckpts:
            if isinstance(c, dict) and c.get("id") and c.get("source"):
                by_id[c["id"]] = {
                    "id": str(c["id"]),
                    "name": str(c.get("name") or c["id"]),
                    "source": str(c["source"]),
                    "family": str(c.get("family") or "SDXL 1.0"),
                    "notes": str(c.get("notes") or ""),
                    "builtin": bool(c.get("builtin", False)),
                }
        self.checkpoints = list(by_id.values())

        self.loras = []
        seen_lora_ids = set()
        for lr in data.get("loras") or []:
            if isinstance(lr, dict) and lr.get("id") and lr.get("source") and lr["id"] not in seen_lora_ids:
                seen_lora_ids.add(lr["id"])
                base_hint = str(lr.get("base_hint") or "")
                trigs = str(lr.get("trigger_words") or "")
                fam = str(lr.get("family") or "").strip()
                if not fam or fam == "Não identificada":
                    fam = infer_sdxl_family(
                        base_hint,
                        [t.strip() for t in trigs.split(",") if t.strip()],
                        str(lr.get("name") or ""),
                    )
                self.loras.append(
                    {
                        "id": str(lr["id"]),
                        "name": str(lr.get("name") or lr["id"]),
                        "source": str(lr["source"]),
                        "default_weight": float(lr.get("default_weight", 0.85)),
                        "trigger_words": trigs,
                        "base_hint": base_hint,
                        "family": fam or "Não identificada",
                    }
                )

        merged_presets = dict(DEFAULT_POSITIVE_PRESETS)
        for k, v in (data.get("positive_presets") or {}).items():
            if isinstance(k, str) and isinstance(v, str):
                merged_presets[k] = v
        self.positive_presets = merged_presets

    def _write_backup_zip(self):
        os.makedirs(os.path.dirname(self.backup_zip_path), exist_ok=True)
        if os.path.exists(self.storage_path):
            with zipfile.ZipFile(self.backup_zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.write(self.storage_path, arcname="studio_library.json")

    def save(self):
        payload = {
            "version": 3.1,
            "checkpoints": self.checkpoints,
            "loras": self.loras,
            "positive_presets": self.positive_presets,
        }
        os.makedirs(os.path.dirname(self.storage_path), exist_ok=True)
        with open(self.storage_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        self._write_backup_zip()

        if os.path.exists("/content/drive/MyDrive"):
            try:
                os.makedirs(DRIVE_OUTPUT_DIR, exist_ok=True)
                with open(DRIVE_LIBRARY_FILE, "w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False, indent=2)
            except Exception:
                pass

    # ---------- Consultas para UI ----------

    def get_checkpoint_choices(self) -> List[Tuple[str, str]]:
        return [(f"{c['name']} [{c['family']}]", c["id"]) for c in self.checkpoints]

    def get_removable_checkpoint_choices(self) -> List[Tuple[str, str]]:
        return [(c["name"], c["id"]) for c in self.checkpoints if not c.get("builtin")]

    def get_lora_choices(self) -> List[Tuple[str, str]]:
        choices = [("Nenhum LoRA", "none")]
        for lr in self.loras:
            fam = lr.get("family") or "Não identificada"
            choices.append((f"{lr['name']} [{fam}] (peso {lr['default_weight']:.2f})", lr["id"]))
        return choices

    def get_removable_lora_choices(self) -> List[Tuple[str, str]]:
        return [(f"{lr['name']} [{lr.get('family', '?')}]", lr["id"]) for lr in self.loras]

    def get_positive_preset_names(self) -> List[str]:
        return list(self.positive_presets.keys())

    def get_checkpoint(self, ckpt_id: str) -> Dict[str, Any]:
        for c in self.checkpoints:
            if c["id"] == ckpt_id:
                return c
        return self.checkpoints[0]

    def get_lora(self, lora_id: str) -> Optional[Dict[str, Any]]:
        if not lora_id or lora_id == "none":
            return None
        for lr in self.loras:
            if lr["id"] == lora_id:
                return lr
        return None

    def get_compatibility_markdown(self, ckpt_id: str, lora_id: str) -> str:
        ckpt = self.get_checkpoint(ckpt_id)
        lr = self.get_lora(lora_id)
        if not lr:
            _, msg = evaluate_compatibility(ckpt["family"], "", "")
            return msg
        _, msg = evaluate_compatibility(ckpt["family"], lr.get("family", "Não identificada"), lr["name"])
        return msg

    def get_matching_checkpoints_for_family(self, family: str) -> str:
        if not family or family == "Não identificada":
            return "Indefinido (re-classifique)"
        exact = [c["name"] for c in self.checkpoints if c["family"] == family]
        if exact:
            return ", ".join(exact[:3])
        if family in ("Illustrious", "NoobAI"):
            alt = [c["name"] for c in self.checkpoints if c["family"] in ("Illustrious", "NoobAI")]
            if alt:
                return ", ".join(alt[:3]) + " (compatível)"
        return f"⚠️ Nenhum Checkpoint {family} cadastrado"

    def get_summary_markdown(self) -> str:
        lines = ["### Checkpoints Salvos"]
        for c in self.checkpoints:
            tag = "Nativo" if c.get("builtin") else "Custom"
            lines.append(f"- **{c['name']}** (`{c['family']}` | {tag}) — `{c['source'][:70]}`")

        lines.append("\n### Matriz de Compatibilidade dos LoRAs Salvos")
        if not self.loras:
            lines.append("*Nenhum LoRA cadastrado ainda.*")
        else:
            lines.append("| LoRA | Família | Treinado em | Checkpoints Compatíveis na sua Biblioteca |")
            lines.append("| :--- | :--- | :--- | :--- |")
            for lr in self.loras:
                fam = lr.get("family") or "Não identificada"
                base_h = (lr.get("base_hint") or "—")[:32]
                matches = self.get_matching_checkpoints_for_family(fam)
                lines.append(f"| **{lr['name']}** | `{fam}` | `{base_h}` | {matches} |")
        return "\n".join(lines)

    # ---------- Cadastro, Validação, Re-classificação e Remoção ----------

    def add_checkpoint(
        self,
        name: str,
        source: str,
        family: str = "SDXL 1.0",
        validate_now: bool = False,
        civitai_token: str = "",
        civitai_red_token: str = "",
    ) -> Tuple[str, str]:
        src = (source or "").strip()
        if not src:
            raise ValueError("Informe o link (Civitai/Hugging Face) ou caminho local do Checkpoint.")
        label = (name or "").strip() or os.path.basename(src.split("?")[0]) or "Checkpoint Custom"
        notes = ""

        if validate_now and (src.startswith("http") or src.endswith(".safetensors")):
            local_path = (
                download_with_curl(
                    src, CACHE_DIR, civitai_token=civitai_token, civitai_red_token=civitai_red_token
                )
                if src.startswith("http")
                else src
            )
            info = inspect_safetensors_file(local_path)
            if info["kind"] in ("lora_sdxl", "lora_sd15", "lora_lycoris"):
                raise ValueError(
                    f"Arquivo identificado como LoRA ({info['size_mb']} MB). "
                    "Cadastre-o na seção de LoRAs abaixo, não em Checkpoints."
                )
            if not info["compatible_sdxl"] and info["kind"] != "unknown":
                raise ValueError(info["summary"])
            notes = info["summary"]
            if family == "SDXL 1.0" and info["family"] in CHECKPOINT_FAMILIES:
                family = info["family"]

        new_id = _slugify(label, "ckpt")
        self.checkpoints.append(
            {
                "id": new_id,
                "name": label,
                "source": src,
                "family": family if family in CHECKPOINT_FAMILIES else "SDXL 1.0",
                "notes": notes,
                "builtin": False,
            }
        )
        self.save()
        msg = f"Checkpoint '{label}' salvo na Biblioteca ({family})."
        if notes:
            msg += f" Validação: {notes}"
        ui_log(msg)
        return new_id, msg

    def add_lora(
        self,
        name: str,
        source: str,
        default_weight: float = 0.85,
        trigger_words: str = "",
        family_override: str = "Auto (detectar do arquivo)",
        validate_now: bool = True,
        civitai_token: str = "",
        civitai_red_token: str = "",
    ) -> Tuple[str, str]:
        src = (source or "").strip()
        if not src:
            raise ValueError("Informe o link (Civitai/Hugging Face) ou caminho local do LoRA.")
        label = (name or "").strip() or os.path.basename(src.split("?")[0]) or "LoRA Custom"
        trig_final = (trigger_words or "").strip()
        base_hint = ""
        detected_family = "Não identificada"
        details = ""

        if validate_now and (src.startswith("http") or src.endswith(".safetensors")):
            local_path = (
                download_with_curl(
                    src, LORA_CACHE_DIR, civitai_token=civitai_token, civitai_red_token=civitai_red_token
                )
                if src.startswith("http")
                else src
            )
            info = inspect_safetensors_file(local_path)
            if info["kind"] in ("checkpoint_sdxl", "checkpoint_sdxl_no_clip", "checkpoint_sd15"):
                raise ValueError(
                    f"Arquivo identificado como Checkpoint Base ({info['size_mb']} MB). "
                    "Cadastre-o na seção de Checkpoints acima, não em LoRAs."
                )
            if not info["compatible_sdxl"] and info["kind"] != "unknown":
                raise ValueError(info["summary"])
            base_hint = info.get("base_model_hint") or ""
            detected_family = info.get("family") or "Não identificada"
            detected_tags = info.get("trigger_words") or []
            if not trig_final and detected_tags:
                trig_final = ", ".join(detected_tags[:5])
            details = info["summary"]
            if base_hint:
                details += f" | Treinado em: {base_hint}"
            if detected_tags:
                details += f" | Tags detectadas: {', '.join(detected_tags[:6])}"

        if family_override and family_override != "Auto (detectar do arquivo)":
            final_family = family_override
        else:
            final_family = detected_family
            if final_family == "Não identificada":
                final_family = infer_sdxl_family(
                    base_hint, [t.strip() for t in trig_final.split(",") if t.strip()], label
                )

        new_id = _slugify(label, "lora")
        self.loras.append(
            {
                "id": new_id,
                "name": label,
                "source": src,
                "default_weight": float(default_weight),
                "trigger_words": trig_final,
                "base_hint": base_hint,
                "family": final_family,
            }
        )
        self.save()
        msg = f"LoRA '{label}' salvo na Biblioteca (Família: {final_family} | peso {float(default_weight):.2f})."
        if details:
            msg += f" {details}"
        ui_log(msg)
        return new_id, msg

    def reclassify_saved_loras(self, civitai_token: str = "", civitai_red_token: str = "") -> str:
        """Inspeciona LoRAs ja cadastrados para detectar familia e modelo base de treino."""
        if not self.loras:
            return "Nenhum LoRA salvo para re-classificar."
        updated = 0
        errors = 0
        for lr in self.loras:
            src = lr.get("source", "")
            try:
                if src.startswith("http"):
                    local_path = download_with_curl(
                        src, LORA_CACHE_DIR, civitai_token=civitai_token, civitai_red_token=civitai_red_token
                    )
                else:
                    local_path = src
                if os.path.isfile(local_path) and local_path.endswith(".safetensors"):
                    info = inspect_safetensors_file(local_path)
                    if info.get("base_model_hint"):
                        lr["base_hint"] = info["base_model_hint"]
                    if info.get("family") and info["family"] != "Não identificada":
                        lr["family"] = info["family"]
                    elif lr.get("family") in ("", "Não identificada"):
                        lr["family"] = infer_sdxl_family(
                            lr.get("base_hint", ""),
                            [t.strip() for t in lr.get("trigger_words", "").split(",") if t.strip()],
                            lr.get("name", ""),
                        )
                    updated += 1
            except Exception as exc:
                errors += 1
                ui_log(f"Falha ao inspecionar LoRA '{lr.get('name')}': {exc}", "WARNING")
        self.save()
        msg = f"Re-classificação concluída: {updated} LoRA(s) analisado(s)" + (
            f", {errors} falha(s) (verifique tokens/links)." if errors else "."
        )
        ui_log(msg)
        return msg

    def remove_checkpoint(self, ckpt_id: str) -> str:
        before = len(self.checkpoints)
        self.checkpoints = [c for c in self.checkpoints if c["id"] != ckpt_id or c.get("builtin")]
        if len(self.checkpoints) < before:
            self.save()
            return "Checkpoint removido da Biblioteca."
        return "Selecione um checkpoint customizado para remover (modelos nativos não são removidos)."

    def remove_lora(self, lora_id: str) -> str:
        before = len(self.loras)
        self.loras = [lr for lr in self.loras if lr["id"] != lora_id]
        if len(self.loras) < before:
            self.save()
            return "LoRA removido da Biblioteca."
        return "Nenhum LoRA selecionado para remover."

    def save_positive_preset(self, preset_name: str, preset_text: str) -> str:
        name = (preset_name or "").strip()
        if not name:
            raise ValueError("Digite um nome para salvar o Preset de Prompt Positivo.")
        self.positive_presets[name] = (preset_text or "").strip()
        self.save()
        return f"Preset de Prompt Positivo '{name}' salvo."

    def export_backup_zip(self) -> str:
        self.save()
        return self.backup_zip_path

    def import_backup_file(self, uploaded_path: str) -> str:
        if not uploaded_path or not os.path.exists(uploaded_path):
            raise ValueError("Selecione um arquivo .zip ou .json de backup válido.")

        if uploaded_path.lower().endswith(".zip"):
            with zipfile.ZipFile(uploaded_path, "r") as zf:
                json_names = [n for n in zf.namelist() if n.lower().endswith(".json")]
                if not json_names:
                    raise ValueError("O arquivo .zip não contém nenhum arquivo .json de biblioteca.")
                data = json.loads(zf.read(json_names[0]).decode("utf-8"))
        else:
            with open(uploaded_path, "r", encoding="utf-8") as f:
                data = json.load(f)

        self._apply_loaded_data(data)
        self.save()
        msg = (
            f"Backup importado com sucesso! "
            f"{len(self.checkpoints)} checkpoints, {len(self.loras)} LoRAs e "
            f"{len(self.positive_presets)} presets restaurados."
        )
        ui_log(msg)
        return msg


LIBRARY = StudioLibrary()
