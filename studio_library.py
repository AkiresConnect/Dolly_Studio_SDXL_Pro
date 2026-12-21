"""Biblioteca persistente unificada V5.4 — Modelos & LoRAs (Imagem + Vídeo + Ambos), Grupos, Presets, Recipes e Backup."""
import copy
from html import escape
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

from studio_civitai import base_for, direct_url, validate_transformer
from studio_core import (
    CACHE_DIR,
    DEFAULT_OUTPUT_DIR,
    DIT_IMAGE_FAMILIES,
    DRIVE_OUTPUT_DIR,
    LORA_CACHE_DIR,
    cached_checkpoint,
    cached_lora_file,
    download_with_curl,
    infer_sdxl_family,
    inspect_safetensors_file,
    is_dit_image_model,
    ui_log,
    weights_root,
)
from studio_presets import DEFAULT_POSITIVE_PRESETS
from studio_storage import (
    FORMAT,
    MIX_DEFAULTS,
    RECIPE_FIELDS,
    atomic_write,
    encode,
    merge,
    read_backup,
    validate,
    write_zip,
)

LOCAL_LIBRARY_FILE = os.path.join(DEFAULT_OUTPUT_DIR, "studio_library.json")
LOCAL_BACKUP_ZIP = os.path.join(DEFAULT_OUTPUT_DIR, "dolly_biblioteca_backup.zip")
DRIVE_LIBRARY_FILE = os.path.join(DRIVE_OUTPUT_DIR, "studio_library.json")

DEFAULT_CHECKPOINT_ID = "pony_v6_xl"

REMOVED_LEGACY_CHECKPOINT_IDS = {"juggernaut_v9", "realvis_v4", "animagine_31"}
REMOVED_LEGACY_CHECKPOINT_SOURCES = {
    "RunDiffusion/Juggernaut-XL-v9",
    "SG161222/RealVisXL_V4.0",
    "cagliostrolab/animagine-xl-3.1",
}

BUILTIN_CHECKPOINTS: List[Dict[str, Any]] = [
    {
        "id": "pony_v6_xl",
        "name": "Pony Diffusion V6 XL (Padrão · Pony/SDXL)",
        "source": "Runware/pony-xl-v6-diffusers",
        "family": "Pony",
        "arch": "sdxl",
        "notes": "Checkpoint padrão versátil para personagens, ilustrações estilizadas e composições SDXL/Pony.",
        "builtin": True,
    },
    {
        "id": "krea_2_turbo",
        "name": "Krea 2 Turbo (MMDiT · 8 passos)",
        "source": "krea/Krea-2-Turbo",
        "family": "Krea 2",
        "arch": "dit",
        "pipeline_class": "Krea2Pipeline",
        "notes": "Modelo de imagem Krea 2 destilado (8 passos, CFG 0.0) com altíssima fidelidade estética.",
        "builtin": True,
    },
    {
        "id": "zimage_turbo",
        "name": "Z-Image Turbo (Ultra Rápido · 8 passos)",
        "source": "Tongyi-MAI/Z-Image-Turbo",
        "family": "Z-Image",
        "arch": "dit",
        "pipeline_class": "ZImagePipeline",
        "notes": "Modelo de imagem leve e ultra-rápido (8 passos, CFG 0.0), ideal para T4/L4.",
        "builtin": True,
    },
    {
        "id": "flux_1_schnell",
        "name": "FLUX.1 Schnell (BFL · 4 passos)",
        "source": "black-forest-labs/FLUX.1-schnell",
        "family": "FLUX",
        "arch": "dit",
        "pipeline_class": "FluxPipeline",
        "notes": "FLUX.1 destilado em 4 passos (CFG 0.0) para geração rápida de imagens.",
        "builtin": True,
    },
    {
        "id": "flux_1_dev",
        "name": "FLUX.1 Dev (BFL · Alta Qualidade)",
        "source": "black-forest-labs/FLUX.1-dev",
        "family": "FLUX",
        "arch": "dit",
        "pipeline_class": "FluxPipeline",
        "notes": "FLUX.1 completo para máxima qualidade e LoRAs FLUX.1 (requer HF_TOKEN com acesso aprovado).",
        "builtin": True,
    },
    {
        "id": "flux_2_klein",
        "name": "FLUX.2 Klein 4B (BFL · Nova Geração)",
        "source": "black-forest-labs/FLUX.2-klein-4B",
        "family": "FLUX",
        "arch": "dit",
        "pipeline_class": "Flux2KleinPipeline",
        "notes": "Variante compacta 4B da linha FLUX.2 (~13GB VRAM).",
        "builtin": True,
    },
    {
        "id": "qwen_image",
        "name": "Qwen Image (Multilíngue PT/EN)",
        "source": "Qwen/Qwen-Image",
        "family": "Qwen Image",
        "arch": "dit",
        "pipeline_class": "QwenImagePipeline",
        "notes": "Modelo de imagem com compreensão nativa multilíngue e renderização precisa de texto.",
        "builtin": True,
    },
]

CHECKPOINT_FAMILIES = [
    "Pony",
    "SDXL 1.0",
    "Illustrious",
    "NoobAI",
    "FLUX",
    "Krea 2",
    "Qwen Image",
    "Z-Image",
]

LORA_FAMILY_CHOICES = [
    "Auto (detectar do arquivo)",
    "Pony",
    "SDXL 1.0",
    "Illustrious",
    "NoobAI",
    "FLUX",
    "Krea 2",
    "Qwen Image",
    "Z-Image",
    "Não identificada",
]

LORA_GROUP_CHOICES = [
    "Geral",
    "Personagem",
    "Estilo",
    "Roupa / Acessório",
    "Pose / Ação",
    "Iluminação / Qualidade",
    "Aceleração / Turbo",
    "Cenário",
]

VIDEO_LORA_GROUP_CHOICES = [
    "Geral",
    "Personagem / Sujeito",
    "Estilo Visual",
    "Movimento / Câmera",
    "Aceleração / Turbo",
    "Iluminação / Atmosfera",
    "Física / Efeitos",
]

LORA_SCOPE_CHOICES = [
    ("Apenas Imagem", "image"),
    ("Ambos (Imagem + Vídeo)", "both"),
]


def _slugify(text: str, prefix: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "").strip().lower()).strip("_")
    return f"{prefix}_{clean[:28]}_{uuid.uuid4().hex[:12]}"


def _normalize_video_family_str(raw_model: str) -> str:
    val = (raw_model or "").strip()
    aliases = {
        "Wan": "Wan 2.2",
        "Wan 2.1": "Wan 2.2",
        "Wan 2.2": "Wan 2.2",
        "MiniMax": "MiniMax H3",
        "MiniMax H3": "MiniMax H3",
        "LTX": "LTX Video",
        "LTX Video": "LTX Video",
        "Hunyuan": "HunyuanVideo",
        "HunyuanVideo": "HunyuanVideo",
    }
    return aliases.get(val, val or "Wan 2.2")


def evaluate_compatibility(ckpt_family: str, lora_family: str, lora_name: str = "") -> Tuple[str, str]:
    if not lora_name:
        return "neutral", f"**Compatibilidade:** Nenhum LoRA ativo — Modelo **`[{ckpt_family}]`**."
    lf, cf = (lora_family or "Não identificada").strip(), (ckpt_family or "Pony").strip()
    if lf in ("Não identificada", "Auto (detectar do arquivo)", ""):
        return "info", f"**Compatibilidade:** ℹ️ Família do LoRA **{lora_name}** não identificada (Modelo: **`[{cf}]`**)."
    if cf == lf:
        return "ideal", f"**Compatibilidade:** 🟢 **IDEAL** — Modelo **`[{cf}]`** + LoRA **{lora_name} `[{lf}]`**."
    if {cf, lf} == {"Illustrious", "NoobAI"}:
        return "ideal", f"**Compatibilidade:** 🟢 **ALTA** — Modelo **`[{cf}]`** + LoRA **{lora_name} `[{lf}]`** (mesma linhagem)."
    if (cf in DIT_IMAGE_FAMILIES) != (lf in DIT_IMAGE_FAMILIES):
        return (
            "incompatible",
            f"**Compatibilidade:** 🔴 **ARQUITETURAS DISTINTAS** — Modelo **`[{cf}]`** não aceita LoRA **`[{lf}]`**. Selecione um modelo `{lf}`.",
        )
    return (
        "partial",
        f"**Compatibilidade:** 🟡 **FAMÍLIAS CRUZADAS** — Modelo **`[{cf}]`** + LoRA **{lora_name} `[{lf}]`**. Recomendado usar modelo **`{lf}`**.",
    )


class StudioLibrary:
    """Biblioteca persistente V5.4: Modelos & LoRAs (Imagem + Vídeo + Ambos), Grupos, Presets, Recipes, Backup ZIP."""

    def __init__(self, storage_path: str = LOCAL_LIBRARY_FILE, backup_zip_path: str = LOCAL_BACKUP_ZIP):
        self.storage_path = storage_path
        self.backup_zip_path = backup_zip_path
        self.checkpoints: List[Dict[str, Any]] = []
        self.loras: List[Dict[str, Any]] = []
        self.positive_presets: Dict[str, str] = {}
        self.video_loras: Dict[str, Dict[str, Any]] = {}
        self.recipes: Dict[str, Dict[str, Any]] = {}
        self._load_or_init()

    def _default_data(self) -> Dict[str, Any]:
        return {
            "version": 5.4,
            "format": FORMAT,
            "recipes": {},
            "checkpoints": [dict(c) for c in BUILTIN_CHECKPOINTS],
            "loras": [],
            "video_loras": {},
            "positive_presets": dict(DEFAULT_POSITIVE_PRESETS),
        }

    def _load_or_init(self):
        self.sync_status = "Biblioteca local. Baixe o ZIP antes de encerrar o Colab."
        self.drive_path = (
            DRIVE_LIBRARY_FILE
            if (self.storage_path == LOCAL_LIBRARY_FILE and os.path.isdir(os.path.dirname(DRIVE_OUTPUT_DIR)))
            else None
        )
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
        for r in self.recipes.values():
            if r.get("ckpt_id") in REMOVED_LEGACY_CHECKPOINT_IDS:
                r["ckpt_id"] = DEFAULT_CHECKPOINT_ID

        migrated = []
        raw_vloras = copy.deepcopy(data.get("video_loras", {}))
        self.video_loras = {}
        for vname, vrow in raw_vloras.items():
            if not isinstance(vrow, dict):
                continue
            fam = _normalize_video_family_str(vrow.get("model", "Wan 2.2"))
            if fam == "CogVideoX" or vrow.get("model") in ("Wan 2.1", "LTX Video · 0.9.5"):
                continue
            if fam in DIT_IMAGE_FAMILIES or fam == "Krea":
                sha = vrow.get("sha") or ""
                path = Path(weights_root()) / "video_loras" / f"{sha}.safetensors"
                source = str(path) if sha and path.is_file() else vrow.get("source")
                if not source and sha:
                    source = str(path)
                if source:
                    migrated.append(dict(vrow, id="legacy_" + uuid.uuid5(uuid.NAMESPACE_URL, vname).hex,
                                         name=vname, family="Krea 2" if fam == "Krea" else fam,
                                         source=source, manual_family=True, scope="image"))
                continue
            self.video_loras[vname] = {
                "type": vrow.get("type") if vrow.get("type") in ("video", "both") else "video",
                "model": fam,
                "model_target": str(vrow.get("model_target") or "Todos da família"),
                "group": str(vrow.get("group") or "Geral"),
                "mode": vrow.get("mode") if vrow.get("mode") in ("Texto", "Imagem", "Ambos") else "Ambos",
                "sha": str(vrow.get("sha") or ""),
                "source": str(vrow.get("source") or ""),
                "base_hint": str(vrow.get("base_hint") or ""),
                "trigger_words": str(vrow.get("trigger_words") or ""),
                "default_weight": float(vrow.get("default_weight", 0.75)),
                "notes": str(vrow.get("notes") or ""),
            }

        loaded_ckpts = data.get("checkpoints") or []
        by_id = {c["id"]: dict(c) for c in BUILTIN_CHECKPOINTS}
        for c in loaded_ckpts:
            if not isinstance(c, dict) or not c.get("id") or not c.get("source"):
                continue
            cid = str(c["id"])
            csrc = str(c["source"])
            if cid in by_id:
                continue
            if cid in REMOVED_LEGACY_CHECKPOINT_IDS or (c.get("builtin") and csrc in REMOVED_LEGACY_CHECKPOINT_SOURCES):
                continue
            fam = str(c.get("family") or "Pony")
            arch = str(c.get("arch") or ("dit" if is_dit_image_model(csrc, family=fam) else "sdxl"))
            by_id[cid] = {
                "id": cid,
                "name": str(c.get("name") or cid),
                "source": csrc,
                "family": fam if fam in CHECKPOINT_FAMILIES else "SDXL 1.0",
                "arch": arch,
                "pipeline_class": str(c.get("pipeline_class") or ""),
                "component_repo": str(c.get("component_repo") or ""),
                "notes": str(c.get("notes") or ""),
                "builtin": False,
            }
        self.checkpoints = list(by_id.values())

        self.loras = []
        seen = set()
        for lr in [*(data.get("loras") or []), *migrated]:
            if isinstance(lr, dict) and lr.get("id") and lr.get("source") and lr["id"] not in seen:
                seen.add(lr["id"])
                base_hint = str(lr.get("base_hint") or "")
                trigs = str(lr.get("trigger_words") or "")
                fam = str(lr.get("family") or "").strip()
                if not fam or fam == "Não identificada":
                    fam = infer_sdxl_family(
                        base_hint, [t.strip() for t in trigs.split(",") if t.strip()], str(lr.get("name") or "")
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
                        "group": str(lr.get("group") or "Geral"),
                        "scope": str(lr.get("scope") or "image"),
                        "manual_family": bool(lr.get("manual_family")),
                    }
                )

        merged = dict(DEFAULT_POSITIVE_PRESETS)
        for k, v in (data.get("positive_presets") or {}).items():
            if isinstance(k, str) and isinstance(v, str):
                merged[k] = v
        self.positive_presets = merged

    def payload(self) -> Dict[str, Any]:
        return dict(
            version=5.4,
            format=FORMAT,
            checkpoints=self.checkpoints,
            loras=self.loras,
            video_loras=self.video_loras,
            positive_presets=self.positive_presets,
            recipes=self.recipes,
        )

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
            if previous == raw:
                return
            if read_backup(file) != self._previous:
                atomic_write(file.with_name(f"anterior_{time.time_ns()}.json"), previous)
            atomic_write(file.with_suffix(".previous.json"), previous)
        atomic_write(path, raw)

    def save_recipe(self, name, values):
        name = (name or "").strip()
        if not name:
            raise ValueError("Digite um nome para a configuração.")
        fields = RECIPE_FIELDS if len(values) == len(RECIPE_FIELDS) else [*RECIPE_FIELDS, *MIX_DEFAULTS]
        recipe = dict(zip(fields, values, strict=True))
        for f, v in recipe.items():
            if v is None:
                recipe[f] = -1 if f == "seed" else ""
        if recipe.get("ckpt_id") in REMOVED_LEGACY_CHECKPOINT_IDS:
            recipe["ckpt_id"] = DEFAULT_CHECKPOINT_ID
        self.recipes[name] = recipe
        self.save()

    # ========== CONSULTAS UI ==========

    def resolve_checkpoint_id(self, ckpt_id: str) -> str:
        if any(c["id"] == ckpt_id for c in self.checkpoints):
            return ckpt_id
        if ckpt_id in REMOVED_LEGACY_CHECKPOINT_IDS and self.checkpoints:
            return DEFAULT_CHECKPOINT_ID
        return ckpt_id

    def get_checkpoint_choices(self, family_filter: str = "Todos") -> List[Tuple[str, str]]:
        result: List[Tuple[str, str]] = []
        sdxl_group = {"Pony", "SDXL 1.0", "Illustrious", "NoobAI"}
        for c in self.checkpoints:
            fam = c.get("family", "Pony")
            if family_filter and family_filter != "Todos":
                if family_filter == "SDXL / Pony" and fam not in sdxl_group:
                    continue
                elif family_filter == "Modernos (DiT)" and fam not in DIT_IMAGE_FAMILIES:
                    continue
                elif family_filter not in ("SDXL / Pony", "Modernos (DiT)") and fam != family_filter:
                    continue
            short = c["name"].split(" (")[0] if c.get("builtin") else c["name"]
            origin = "Civitai · " if "civitai." in c["source"] else ""
            result.append((f"{origin}{short} [{fam}]", c["id"]))
        return result

    def get_removable_checkpoint_choices(self) -> List[Tuple[str, str]]:
        return [(f"{c['name']} [{c.get('family', 'SDXL 1.0')}]", c["id"]) for c in self.checkpoints if not c.get("builtin")]

    def get_lora_choices(self, family_filter: str = "Todos", group_filter: str = "Todos") -> List[Tuple[str, str]]:
        choices = [("Nenhum LoRA", "none")]
        for lr in self.loras:
            fam = lr.get("family") or "Não identificada"
            grp = lr.get("group") or "Geral"
            if family_filter and family_filter != "Todos" and fam != family_filter:
                continue
            if group_filter and group_filter != "Todos" and grp != group_filter:
                continue
            grp_tag = f" · {grp}" if grp and grp != "Geral" else ""
            choices.append((f"{lr['name']} [{fam}{grp_tag}]", lr["id"]))
        return choices

    def get_removable_lora_choices(self) -> List[Tuple[str, str]]:
        return [
            (f"{lr['name']} [{lr.get('family', '?')} · {lr.get('group', 'Geral')}]", lr["id"])
            for lr in self.loras
        ]

    def get_video_lora_choices(
        self,
        model_family: str = "",
        modality: str = "",
        group: str = "Todos",
        model_target: str = "",
    ) -> List[Tuple[str, str]]:
        choices = [("Nenhum", "none")]
        norm_fam = _normalize_video_family_str(model_family) if model_family else ""
        for key, row in self.video_loras.items():
            row_fam = _normalize_video_family_str(row.get("model", ""))
            if norm_fam and row_fam != norm_fam:
                continue
            if modality and row.get("mode", "Ambos") not in ("Ambos", modality):
                continue
            row_grp = row.get("group") or "Geral"
            if group and group != "Todos" and row_grp != group:
                continue
            row_target = row.get("model_target") or "Todos da família"
            if model_target and row_target not in ("Todos da família", "", model_target):
                continue
            grp_txt = f" · {row_grp}" if row_grp != "Geral" else ""
            choices.append((f"{key} [{row_fam}{grp_txt} · {row.get('mode', 'Ambos')}]", key))
        return choices

    def get_positive_preset_names(self) -> List[str]:
        return list(self.positive_presets.keys())

    def get_checkpoint(self, ckpt_id: str) -> Dict[str, Any]:
        resolved = self.resolve_checkpoint_id(ckpt_id)
        for c in self.checkpoints:
            if c["id"] == resolved:
                return c
        raise ValueError("Checkpoint indisponível.")

    def get_lora(self, lora_id: str) -> Optional[Dict[str, Any]]:
        if not lora_id or lora_id == "none":
            return None
        for lr in self.loras:
            if lr["id"] == lora_id:
                return lr
        raise ValueError("LoRA indisponível.")

    def get_video_lora(self, lora_id: str) -> Optional[Dict[str, Any]]:
        if not lora_id or lora_id == "none":
            return None
        return self.video_loras.get(lora_id)

    def get_compatibility_markdown(self, ckpt_id: str, lora_id: str) -> str:
        ckpt = self.get_checkpoint(ckpt_id)
        lr = self.get_lora(lora_id)
        if not lr:
            return evaluate_compatibility(ckpt["family"], "", "")[1]
        return evaluate_compatibility(ckpt["family"], lr.get("family", "Não identificada"), lr["name"])[1]

    def get_matching_checkpoints_for_family(self, family: str) -> str:
        if not family or family == "Não identificada":
            return "Indefinido (re-classifique)"
        exact = [
            c["name"].split(" (")[0] if c.get("builtin") else c["name"]
            for c in self.checkpoints
            if c["family"] == family
        ]
        if exact:
            return ", ".join(exact[:3])
        if family in ("Illustrious", "NoobAI"):
            alt = [c["name"] for c in self.checkpoints if c["family"] in ("Illustrious", "NoobAI")]
            if alt:
                return ", ".join(alt[:3]) + " (compatível)"
        return f"⚠️ Nenhum Modelo {family} cadastrado"

    # ========== EDIÇÃO / CADASTRO ==========

    def edit_lora(
        self,
        lid: str,
        name: str,
        source: str,
        base: str,
        family: str,
        triggers: str,
        weight: float,
        group: Optional[str] = None,
        scope: Optional[str] = None,
    ):
        item = self.get_lora(lid)
        if not item or not name.strip() or not source.strip():
            raise ValueError("Escolha um LoRA e informe nome e origem.")
        if family == "Auto (detectar)":
            family = LORA_FAMILY_CHOICES[0]
        if family not in LORA_FAMILY_CHOICES:
            raise ValueError("Escolha uma família.")
        automatic = family.startswith("Auto")
        if automatic:
            family = infer_sdxl_family(base, triggers.split(","), name)
            if family == "Não identificada" and source.strip() == item["source"] and not item.get("manual_family"):
                family = item["family"]
        updates: Dict[str, Any] = dict(
            name=name.strip(),
            source=source.strip(),
            base_hint=base.strip(),
            family=family,
            manual_family=not automatic,
            trigger_words=triggers.strip(),
            default_weight=float(weight),
        )
        if group is not None and group.strip():
            updates["group"] = group.strip()
        if scope in ("image", "both"):
            updates["scope"] = scope
        item.update(**updates)
        self.save()

    def edit_video_lora(
        self,
        old_key: str,
        new_name: str,
        source: str,
        family: str,
        model_target: str,
        group: str,
        mode: str,
        triggers: str,
        default_weight: float = 0.75,
        scope: str = "video",
        notes: str = "",
    ) -> str:
        if not old_key or old_key not in self.video_loras:
            raise ValueError("Selecione um LoRA de vídeo cadastrado para editar.")
        clean_new = (new_name or "").strip()
        if not clean_new:
            raise ValueError("Informe um nome válido para o LoRA de vídeo.")
        if clean_new != old_key and clean_new in self.video_loras:
            raise ValueError(f"Já existe um LoRA de vídeo chamado '{clean_new}'.")
        if mode not in ("Texto", "Imagem", "Ambos"):
            raise ValueError("Modalidade inválida (escolha Texto, Imagem ou Ambos).")

        entry = copy.deepcopy(self.video_loras[old_key])
        clean_src = (source or "").strip()
        if not entry.get("sha") and not clean_src:
            raise ValueError("Este LoRA ainda não foi baixado em disco — mantenha uma URL de origem válida.")

        if clean_src and clean_src != entry.get("source", ""):
            if not clean_src.startswith("https://"):
                raise ValueError("Use uma URL HTTPS para substituir o arquivo.")
            entry.update(sha="", base_hint="")
        norm_fam = _normalize_video_family_str(family)
        entry.update(
            type="both" if scope == "both" else "video",
            model=norm_fam,
            model_target=(model_target or "Todos da família").strip(),
            group=(group or "Geral").strip(),
            mode=mode,
            source=clean_src,
            trigger_words=(triggers or "").strip(),
            default_weight=round(min(max(float(default_weight), 0.05), 1.5), 2),
            notes=(notes or "").strip(),
        )
        if clean_new != old_key:
            del self.video_loras[old_key]
        self.video_loras[clean_new] = entry
        self.save()
        return clean_new

    def summary_html(self) -> str:
        rows = []
        for item in self.loras:
            fam = item.get("family", "Não identificada")
            grp = item.get("group", "Geral")
            disk = "Em disco" if cached_lora_file(item.get("source", "")) else "URL (sob demanda)"
            cells = [
                item["name"],
                grp,
                fam,
                item.get("base_hint") or "—",
                self.get_matching_checkpoints_for_family(fam),
                item.get("trigger_words") or "Sem triggers",
                disk,
            ]
            rows.append("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in cells) + "</tr>")
        if not rows:
            rows.append('<tr><td colspan="7" style="opacity:.7">Nenhum LoRA de imagem cadastrado ainda.</td></tr>')

        vrows = []
        vdir = Path(weights_root()) / "video_loras"
        for key, row in self.video_loras.items():
            sha = row.get("sha", "")
            in_disk = bool(sha and (vdir / f"{sha}.safetensors").is_file())
            disk = "Em disco" if in_disk else "URL (pré-baixável)"
            vcells = [
                key,
                row.get("group", "Geral"),
                row.get("model", "Wan 2.2"),
                row.get("model_target", "Todos da família"),
                row.get("mode", "Ambos"),
                row.get("trigger_words") or "Sem triggers",
                disk,
            ]
            vrows.append("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in vcells) + "</tr>")
        if not vrows:
            vrows.append('<tr><td colspan="7" style="opacity:.7">Nenhum LoRA de vídeo cadastrado ainda.</td></tr>')

        checkpoints = "".join(
            f'<li><b>{escape(c["name"])}</b> · <code>[{escape(c["family"])}]</code> '
            f'({"Em disco" if cached_checkpoint(c["source"], c.get("arch", "")) else "Não baixado"}) — '
            f'{escape(c["source"].split("?")[0])}</li>'
            for c in self.checkpoints
        )
        return (
            f'<section class="matrix-card"><h3>🎨 LoRAs de Imagem ({len(self.loras)})</h3>'
            '<div class="matrix-scroll"><table><thead><tr>'
            "<th>LoRA</th><th>Grupo</th><th>Família</th><th>Base</th><th>Modelos Compatíveis</th><th>Triggers</th><th>Status</th>"
            "</tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table></div>"
            + f'<h3 style="margin-top:16px">🎬 LoRAs de Vídeo ({len(self.video_loras)})</h3>'
            + '<div class="matrix-scroll"><table><thead><tr>'
            "<th>LoRA</th><th>Grupo</th><th>Família</th><th>Modelo Alvo</th><th>Entrada</th><th>Triggers</th><th>Status</th>"
            "</tr></thead><tbody>"
            + "".join(vrows)
            + "</tbody></table></div>"
            + f"<details><summary>Modelos de Imagem Cadastrados ({len(self.checkpoints)})</summary><ul>{checkpoints}</ul></details>"
            + f"<small>{escape(self.sync_status)}</small></section>"
        )

    # ========== CADASTRO CHECKPOINT / MODELO DE IMAGEM ==========

    def add_checkpoint(
        self,
        name: str,
        source: str,
        family: str = "Pony",
        validate_now: bool = False,
        civitai_token: str = "",
        civitai_red_token: str = "",
        component_repo: str = "",
    ) -> Tuple[str, str]:
        src = direct_url((source or "").strip())
        if not src:
            raise ValueError("Informe link, repo Hugging Face ou caminho do Modelo/Checkpoint.")
        label = (name or "").strip() or os.path.basename(src.split("?")[0]) or "Modelo Custom"
        eff_family = family if family in CHECKPOINT_FAMILIES else "Pony"
        arch = "dit" if is_dit_image_model(src, family=eff_family) else "sdxl"
        companion = base_for(eff_family, component_repo) if arch == "dit" and (src.startswith("http") or src.endswith(".safetensors")) else ""
        notes = f"Componentes de {companion}" if companion else ""
        if validate_now and (src.startswith("http") or src.endswith(".safetensors")):
            local_path = (
                download_with_curl(src, CACHE_DIR, civitai_token=civitai_token, civitai_red_token=civitai_red_token)
                if src.startswith("http")
                else src
            )
            info = inspect_safetensors_file(local_path)
            if info["kind"] in ("lora_sdxl", "lora_sd15", "lora_lycoris", "lora_dit_image", "lora_video"):
                raise ValueError(f"Arquivo é LoRA ({info['size_mb']} MB). Cadastre na seção LoRAs.")
            if companion:
                validate_transformer(local_path, eff_family)
            if arch == "sdxl" and not info["compatible_sdxl"] and info["kind"] != "unknown":
                raise ValueError(info["summary"])
            notes = info["summary"]
            if eff_family in ("SDXL 1.0", "Pony") and info["family"] in CHECKPOINT_FAMILIES:
                eff_family = info["family"]
        new_id = _slugify(label, "ckpt")
        self.checkpoints.append(
            {
                "id": new_id,
                "name": label,
                "source": src,
                "family": eff_family,
                "component_repo": companion,
                "arch": arch,
                "notes": notes,
                "builtin": False,
            }
        )
        self.save()
        msg = f"Modelo de imagem '{label}' salvo ({eff_family})."
        if notes:
            msg += f" Validação: {notes}"
        ui_log(msg)
        return new_id, msg

    # ========== CADASTRO LORA IMAGEM ==========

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
        group: str = "Geral",
        scope: str = "image",
    ) -> Tuple[str, str]:
        src = direct_url((source or "").strip())
        if not src:
            raise ValueError("Informe link ou caminho do LoRA.")
        label = (name or "").strip() or os.path.basename(src.split("?")[0]) or "LoRA Custom"
        trig_final = (trigger_words or "").strip()
        base_hint, detected_family, details = "", "Não identificada", ""
        if validate_now and (src.startswith("http") or src.endswith(".safetensors")):
            local_path = (
                download_with_curl(src, LORA_CACHE_DIR, civitai_token=civitai_token, civitai_red_token=civitai_red_token)
                if src.startswith("http")
                else src
            )
            info = inspect_safetensors_file(local_path)
            if info["kind"] in ("checkpoint_sdxl", "checkpoint_sdxl_no_clip", "checkpoint_sd15", "checkpoint_dit_image"):
                raise ValueError(f"Arquivo é Modelo/Checkpoint ({info['size_mb']} MB). Cadastre em Modelos.")
            if not info.get("compatible_image", info["compatible_sdxl"]) and info["kind"] != "unknown":
                raise ValueError(info["summary"])
            base_hint = info.get("base_model_hint") or ""
            detected_family = info.get("family") or "Não identificada"
            if not trig_final and info.get("trigger_words"):
                trig_final = ", ".join(info["trigger_words"][:5])
            details = info["summary"]
            if base_hint:
                details += f" | Treinado em: {base_hint}"
            if info.get("trigger_words"):
                details += f" | Tags: {', '.join(info['trigger_words'][:6])}"
        final_family = (
            family_override if (family_override and not family_override.startswith("Auto")) else detected_family
        )
        if final_family == "Não identificada":
            final_family = infer_sdxl_family(
                base_hint, [t.strip() for t in trig_final.split(",") if t.strip()], label
            )
        clean_group = (group or "Geral").strip()
        clean_scope = "both" if scope == "both" else "image"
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
                "group": clean_group,
                "scope": clean_scope,
                "manual_family": bool(family_override and not family_override.startswith("Auto")),
            }
        )
        self.save()
        msg = f"LoRA '{label}' salvo (Família: {final_family} | Grupo: {clean_group} | peso {float(default_weight):.2f})."
        if details:
            msg += f" {details}"
        ui_log(msg)
        return new_id, msg

    # ========== RECLASSIFICAÇÃO ==========

    def reclassify_saved_loras(self, civitai_token: str = "", civitai_red_token: str = "") -> str:
        if not self.loras:
            return "Nenhum LoRA para re-classificar."
        updated, errors = 0, 0
        for lr in self.loras:
            if lr.get("manual_family"):
                continue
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
        return f"Re-classificação: {updated} analisados" + (f", {errors} falhas" if errors else ".")

    # ========== REMOÇÃO ==========

    def remove_checkpoint(self, ckpt_id: str) -> str:
        before = len(self.checkpoints)
        self.checkpoints = [c for c in self.checkpoints if c["id"] != ckpt_id or c.get("builtin")]
        if len(self.checkpoints) < before:
            self.save()
            return "Modelo removido."
        return "Selecione um modelo customizado (modelos nativos não são removíveis)."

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
        if not name:
            raise ValueError("Digite um nome para o Preset.")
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
        original = Path(self.drive_path or self.backup_zip_path).with_name(
            f"antes_importacao_{time.time_ns()}.zip"
        )
        try:
            write_zip(original, encode(self.payload()))
        except OSError:
            original = Path(self.backup_zip_path).with_name(original.name)
            write_zip(original, encode(self.payload()))
        self._apply_loaded_data(combined)
        self.save()
        return (
            f"Biblioteca mesclada. {len(self.checkpoints)} modelos imagem, {len(self.loras)} LoRAs imagem, "
            f"{len(self.video_loras)} LoRAs vídeo, {len(self.recipes)} configs. Backup anterior: {original}"
        )


LIBRARY = StudioLibrary()
