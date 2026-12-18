"""Motores de vídeo otimizados — suporte multi-modelo, quantização opcional, compilação e offload seguro."""
import gc
import inspect
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import torch
from diffusers.utils import logging as diffusers_logging

from studio_core import BaseEngine, ENGINE, PERSIST_WEIGHTS, ui_log, weights_root
from studio_video_models import (
    CAMERA_PRESETS,
    NEGATIVE_PRESETS,
    QUALITY_PROFILES,
    VIDEO_MODELS,
    VideoModality,
    VideoModelFamily,
    VideoModelSpec,
    compose_camera_prompt,
    get_model_choices,
    get_model_choices_filtered,
    get_model_spec,
    get_negative_prompt,
    get_profile_frames,
    get_profile_resolution_scale,
    get_profile_steps,
    resolve_model_key,
    resolve_profile_key,
    validate_lora_compatibility,
)

diffusers_logging.set_verbosity_error()

# Constantes e dicionário MODELS compatíveis com UI, ferramentas e testes
WAN = "wan22_ti2v_5b"
LTX = "ltx_video_095"


def _build_models_compat_map() -> Dict[str, Dict[str, Tuple[str, str]]]:
    mapping: Dict[str, Dict[str, Tuple[str, str]]] = {}
    for key, spec in VIDEO_MODELS.items():
        modes: Dict[str, Tuple[str, str]] = {}
        if VideoModality.T2V in spec.modalities and spec.pipeline_class_t2v:
            modes["Texto"] = (spec.pipeline_class_t2v, spec.repo_id)
        if (VideoModality.I2V in spec.modalities or VideoModality.TI2V in spec.modalities) and (
            spec.pipeline_class_i2v or spec.pipeline_class_ti2v
        ):
            modes["Imagem"] = (spec.pipeline_class_i2v or spec.pipeline_class_ti2v, spec.repo_id)
        mapping[key] = modes
    return mapping


MODELS: Dict[str, Dict[str, Tuple[str, str]]] = _build_models_compat_map()


def resolve(name: str, image: bool) -> Tuple[str, str]:
    """Valida se o modelo aceita Texto ou Imagem e retorna (pipeline_class_name, repo_id)."""
    key = resolve_model_key(name)
    spec = get_model_spec(key)
    if not spec:
        raise gr.Error(f"Modelo '{name}' não encontrado no registry.")
    mode = "Imagem" if image else "Texto"
    entry = MODELS.get(key, {})
    if mode not in entry:
        raise gr.Error(
            f"{spec.display_name} não suporta {'Image-to-Video' if image else 'Text-to-Video'}. "
            f"{'Remova a foto inicial' if image else 'Envie uma foto inicial'} ou troque de modelo."
        )
    return entry[mode]


# ============================================================
# CONFIGURAÇÕES GLOBAIS DE PERFORMANCE (Seguras por padrão no Colab)
# ============================================================

_MODEL_CPU_CACHE: Dict[Tuple[str, bool], Any] = {}
_MODEL_CACHE_ORDER: List[Tuple[str, bool]] = []
_MAX_CPU_CACHED_MODELS = int(os.getenv("DOLLY_VIDEO_CPU_CACHE", "0"))
_CACHE_LOCK = threading.Lock()

ENABLE_TORCH_COMPILE = os.getenv("DOLLY_TORCH_COMPILE", "0") == "1"
ENABLE_8BIT_QUANTIZATION = os.getenv("DOLLY_8BIT", "0") == "1"
ENABLE_FLASH_ATTN2 = os.getenv("DOLLY_FLASH_ATTN2", "0") == "1"
FORCE_FP16_VAE = False


def clean():
    """Limpeza de memória GPU/CPU."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass


def _build_8bit_quantization_kwargs(dtype: torch.dtype) -> Dict[str, Any]:
    """Cria quantization_config compatível com Diffusers 0.33+/0.43+ se bitsandbytes estiver disponível."""
    try:
        import bitsandbytes  # noqa: F401
        from diffusers import BitsAndBytesConfig, PipelineQuantizationConfig

        bnb_cfg = BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0)
        pipe_q_cfg = PipelineQuantizationConfig(
            quant_mapping={"transformer": bnb_cfg}
        )
        return {"quantization_config": pipe_q_cfg}
    except Exception as exc:
        ui_log(f"[Quantization] Quantização 8-bit indisponível ({exc}); carregando em precisão normal.", "WARNING")
        return {}


def _enable_flash_attention2(pipe):
    """Ativa backend de atenção rápida preservando 3D RoPE dos transformers de vídeo."""
    try:
        if torch.cuda.is_available():
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
        transformer = getattr(pipe, "transformer", None)
        if transformer is not None and hasattr(transformer, "set_attention_backend"):
            try:
                transformer.set_attention_backend("flash")
                ui_log("[FlashAttn2] Backend 'flash' ativado no transformer")
                return pipe
            except Exception:
                pass
        ui_log("[FlashAttn2] PyTorch SDPA (Flash/MemEfficient) habilitado.")
    except Exception as exc:
        ui_log(f"[FlashAttn2] Aviso: {exc}", "WARNING")
    return pipe


def _apply_torch_compile(pipe, use_offload: bool = False):
    """Compila o transformer de forma compatível com offload/LoRA."""
    try:
        mode = "default" if use_offload else "reduce-overhead"
        if hasattr(pipe, "transformer") and pipe.transformer is not None:
            pipe.transformer = torch.compile(
                pipe.transformer, backend="inductor", mode=mode, fullgraph=False, dynamic=True
            )
            ui_log(f"[Compile] Transformer compilado (inductor/{mode})")
    except Exception as exc:
        ui_log(f"[Compile] Falha na compilação: {exc}", "WARNING")
    return pipe


def _manage_cpu_cache(cache_key: Tuple[str, bool], model_obj: Any):
    if _MAX_CPU_CACHED_MODELS <= 0:
        return
    with _CACHE_LOCK:
        if cache_key in _MODEL_CPU_CACHE:
            _MODEL_CACHE_ORDER.remove(cache_key)
            _MODEL_CACHE_ORDER.append(cache_key)
            return
        _MODEL_CPU_CACHE[cache_key] = model_obj
        _MODEL_CACHE_ORDER.append(cache_key)
        while len(_MODEL_CACHE_ORDER) > _MAX_CPU_CACHED_MODELS:
            oldest = _MODEL_CACHE_ORDER.pop(0)
            _MODEL_CPU_CACHE.pop(oldest, None)


def _get_cached_model(cache_key: Tuple[str, bool]) -> Optional[Any]:
    if _MAX_CPU_CACHED_MODELS <= 0:
        return None
    with _CACHE_LOCK:
        if cache_key in _MODEL_CPU_CACHE:
            _MODEL_CACHE_ORDER.remove(cache_key)
            _MODEL_CACHE_ORDER.append(cache_key)
            return _MODEL_CPU_CACHE[cache_key]
    return None


# ============================================================
# VIDEO ENGINE PRINCIPAL
# ============================================================

class VideoEngine(BaseEngine):
    """Engine de vídeo com suporte multi-modelo, LoRAs e gerenciamento unificado de VRAM."""

    def __init__(self):
        super().__init__()
        self.pipe = None
        self.model_key: Optional[str] = None
        self.model_mode: Optional[bool] = None
        self.model_spec: Optional[VideoModelSpec] = None
        self.adapters: Tuple = ()
        self.peer = ENGINE
        ENGINE.peer = self

        self.use_torch_compile = ENABLE_TORCH_COMPILE
        self.use_8bit = ENABLE_8BIT_QUANTIZATION
        self.use_flash_attn2 = ENABLE_FLASH_ATTN2
        self.force_fp16_vae = FORCE_FP16_VAE

        ui_log(
            f"VideoEngine inicializado: {self.gpu_name} ({self.vram_gb:.1f}GB) | "
            f"Compile: {self.use_torch_compile} | 8-bit: {self.use_8bit} | FlashAttn2: {self.use_flash_attn2}"
        )

    def get_status_text(self) -> str:
        if not self.model_key or not self.model_spec:
            return "Vídeo: nenhum modelo carregado."
        spec = self.model_spec
        alloc = torch.cuda.memory_allocated(0) / (1024 ** 3) if torch.cuda.is_available() else 0
        res = torch.cuda.memory_reserved(0) / (1024 ** 3) if torch.cuda.is_available() else 0
        lora_info = f"{len(self.adapters)} LoRA(s)" if self.adapters else "Sem LoRA"
        return (
            f"Vídeo ativo: {spec.display_name} ({'I2V' if self.model_mode else 'T2V'}) · {lora_info} | "
            f"VRAM: {alloc:.2f}GB / {res:.2f}GB | "
            f"Base: {spec.default_resolution[0]}x{spec.default_resolution[1]} @ {spec.default_fps}fps"
        )

    def set_performance_options(
        self,
        torch_compile: Optional[bool] = None,
        quantize_8bit: Optional[bool] = None,
        flash_attn2: Optional[bool] = None,
        fp16_vae: Optional[bool] = None,
    ) -> str:
        changed = False
        if torch_compile is not None and torch_compile != self.use_torch_compile:
            self.use_torch_compile = bool(torch_compile)
            changed = True
        if quantize_8bit is not None and quantize_8bit != self.use_8bit:
            self.use_8bit = bool(quantize_8bit)
            changed = True
        if flash_attn2 is not None and flash_attn2 != self.use_flash_attn2:
            self.use_flash_attn2 = bool(flash_attn2)
            changed = True
        if fp16_vae is not None and fp16_vae != self.force_fp16_vae:
            self.force_fp16_vae = bool(fp16_vae)
            changed = True
        if changed and self.pipe is not None:
            ui_log("Opções de performance de vídeo alteradas — recarregue o modelo para aplicar.")
        return (
            f"Opções de vídeo: Compile={self.use_torch_compile}, 8-bit={self.use_8bit}, "
            f"FlashAttn2={self.use_flash_attn2}, FP16 VAE={self.force_fp16_vae}"
        )

    def unload_all(self) -> str:
        if self.pipe is not None:
            if _MAX_CPU_CACHED_MODELS > 0 and self.model_key is not None and self.vram_gb >= 16:
                try:
                    self.pipe.to("cpu")
                    _manage_cpu_cache((self.model_key, bool(self.model_mode)), self.pipe)
                except Exception:
                    pass
            del self.pipe
            self.pipe = None

        self.model_key = None
        self.model_mode = None
        self.model_spec = None
        self.adapters = ()
        clean()
        return "Motor de vídeo liberado e VRAM limpa."

    def _should_use_cpu_offload(self, spec: VideoModelSpec) -> bool:
        if self.dtype == torch.float32:
            return False
        if self.vram_gb >= max(spec.vram_gb_recommended, 32):
            return False
        return True

    def _should_quantize(self, spec: VideoModelSpec) -> bool:
        return bool(self.use_8bit) and self.vram_gb < spec.vram_gb_recommended

    def load_model(self, name: str, image_mode: bool = False) -> Any:
        key = resolve_model_key(name)
        pipeline_class_name, _ = resolve(key, bool(image_mode))
        spec = get_model_spec(key)
        assert spec is not None

        if (
            self.pipe is not None
            and self.model_key == key
            and self.model_mode == bool(image_mode)
        ):
            return self.pipe

        if 0 < self.vram_gb < spec.vram_gb_min:
            ui_log(
                f"⚠ VRAM ({self.vram_gb:.1f}GB) abaixo do mínimo recomendado ({spec.vram_gb_min}GB) para {spec.display_name}",
                "WARNING",
            )

        cache_key = (key, bool(image_mode))
        cached = _get_cached_model(cache_key)
        if cached is not None:
            self.claim_gpu()
            self.pipe = cached
            self.model_key = key
            self.model_mode = bool(image_mode)
            self.model_spec = spec
            if not self._should_use_cpu_offload(spec) and torch.cuda.is_available():
                self.pipe.to("cuda")
            return self.pipe

        self.claim_gpu()
        if self.pipe is not None:
            self.unload_all()

        ui_log(f"Carregando modelo de vídeo: {spec.display_name} ({spec.repo_id})")
        start_time = time.time()

        try:
            import diffusers as df

            pipeline_class = getattr(df, pipeline_class_name, None) or df.DiffusionPipeline
            dtype = torch.float16 if ("2b" in key.lower() and self.dtype != torch.float32) else self.dtype

            load_kwargs: Dict[str, Any] = {
                "torch_dtype": dtype,
                "low_cpu_mem_usage": True,
            }
            if PERSIST_WEIGHTS:
                load_kwargs["cache_dir"] = str(Path(weights_root()) / "video_hub")

            if spec.vae_class and hasattr(df, spec.vae_class):
                vae_class = getattr(df, spec.vae_class)
                vae_dt = torch.float32 if self.dtype == torch.float32 else getattr(torch, spec.vae_dtype, dtype)
                load_kwargs["vae"] = vae_class.from_pretrained(
                    spec.repo_id,
                    subfolder=spec.vae_subfolder,
                    torch_dtype=vae_dt,
                    cache_dir=load_kwargs.get("cache_dir"),
                )
                ui_log(f"VAE carregado: {spec.vae_class} ({vae_dt})")

            if spec.expand_timesteps:
                load_kwargs["expand_timesteps"] = True

            if self._should_quantize(spec):
                load_kwargs.update(_build_8bit_quantization_kwargs(dtype))

            ui_log("Baixando/carregando pesos do Hub...")
            pipe = pipeline_class.from_pretrained(spec.repo_id, **load_kwargs)

            if spec.scheduler_class and spec.scheduler_config and hasattr(df, spec.scheduler_class):
                scheduler_class = getattr(df, spec.scheduler_class)
                valid_params = set(inspect.signature(scheduler_class.__init__).parameters)
                filtered_cfg = {k: v for k, v in spec.scheduler_config.items() if k in valid_params}
                pipe.scheduler = scheduler_class.from_config(pipe.scheduler.config, **filtered_cfg)

            if hasattr(pipe, "vae") and pipe.vae is not None:
                if hasattr(pipe.vae, "enable_tiling"):
                    pipe.vae.enable_tiling()
                if hasattr(pipe.vae, "enable_slicing"):
                    pipe.vae.enable_slicing()
                if self.force_fp16_vae and self.dtype == torch.float16:
                    pipe.vae.to(dtype=torch.float16)
                    if hasattr(pipe.vae, "config"):
                        pipe.vae.config.force_upcast = False

            if self.use_flash_attn2:
                pipe = _enable_flash_attention2(pipe)

            use_offload = self._should_use_cpu_offload(spec)
            if use_offload and torch.cuda.is_available():
                pipe.enable_model_cpu_offload()
                ui_log(f"CPU Offload habilitado ({self.vram_gb:.1f}GB VRAM)")
            elif torch.cuda.is_available():
                pipe.to("cuda")
                ui_log("Modelo carregado integralmente na GPU")

            if self.use_torch_compile:
                pipe = _apply_torch_compile(pipe, use_offload=use_offload)

            self.pipe = pipe
            self.model_key = key
            self.model_mode = bool(image_mode)
            self.model_spec = spec
            self.adapters = ()

            ui_log(f"Modelo pronto em {time.time() - start_time:.1f}s (offload={use_offload})")
            return pipe

        except torch.cuda.OutOfMemoryError:
            self.unload_all()
            raise gr.Error(
                f"VRAM insuficiente para {spec.display_name}. Tente um modelo menor (ex.: LTX Video ou CogVideoX 2B)."
            )
        except gr.Error:
            self.unload_all()
            raise
        except Exception as exc:
            self.unload_all()
            raise gr.Error(f"Falha ao carregar {spec.display_name}: {exc}")

    def apply_lora(self, lora_path: str, weight: float, name: str = "") -> str:
        return self.apply_multiple_loras([(lora_path, weight, name or Path(lora_path).stem)])

    def apply_multiple_loras(self, loras: List[Tuple[str, float, str]]) -> str:
        if self.pipe is None:
            raise gr.Error("Carregue um modelo primeiro.")
        target = tuple((str(p), float(w), str(n)) for p, w, n in loras if p and w)
        if self.adapters == target:
            if not target:
                return "Sem LoRA ativo."
            desc = " + ".join(f"{n} ({w:.2f})" for _, w, n in target)
            return f"✅ LoRAs ativas: {desc}"

        try:
            if self.adapters and hasattr(self.pipe, "unload_lora_weights"):
                self.pipe.unload_lora_weights()
                self.adapters = ()

            if not target:
                return "LoRAs removidas."

            names = []
            weights = []
            for i, (path, weight, name) in enumerate(target):
                adapter_name = f"lora_{i}"
                self.pipe.load_lora_weights(
                    str(Path(path).parent),
                    weight_name=Path(path).name,
                    adapter_name=adapter_name,
                    local_files_only=True,
                )
                names.append(adapter_name)
                weights.append(weight)

            if names and hasattr(self.pipe, "set_adapters"):
                self.pipe.set_adapters(names, adapter_weights=weights)

            self.adapters = target
            desc = " + ".join(f"{n} ({w:.2f})" for _, w, n in target)
            ui_log(f"LoRAs de vídeo aplicadas: {desc}")
            return f"✅ LoRAs ativas: {desc}"
        except Exception as exc:
            self.unload_all()
            raise gr.Error(f"Falha ao aplicar LoRAs: {exc}")


VIDEO_ENGINE = VideoEngine()


def release() -> str:
    return VIDEO_ENGINE.unload_all()


def get_video_model_choices() -> List[Tuple[str, str]]:
    return get_model_choices()


def get_video_model_choices_filtered(
    modality: Optional[VideoModality] = None,
    family: Optional[VideoModelFamily] = None,
    exclude_experimental: bool = False,
    min_vram: int = 0,
) -> List[Tuple[str, str]]:
    return get_model_choices_filtered(modality, family, exclude_experimental, min_vram)


def estimate_vram_usage(model_key: str, profile: str = "standard_5s", resolution_scale: float = 1.0) -> Dict[str, Any]:
    spec = get_model_spec(model_key)
    if not spec:
        return {"error": "Modelo não encontrado"}
    prof_key = resolve_profile_key(profile)
    profile_data = QUALITY_PROFILES.get(prof_key, QUALITY_PROFILES["standard_5s"])
    base_vram = spec.vram_gb_min
    eff_scale = resolution_scale * float(profile_data.get("resolution_scale", 1.0))
    frames = max(int(profile_data.get("frames", 121)), 1)
    frame_factor = 1.0 if spec.max_frames <= 1 else (frames / 121.0) ** 0.35
    estimated = round(max(base_vram * (eff_scale ** 0.8) * frame_factor, 6.0), 1)
    return {
        "estimated_gb": estimated,
        "min_gb": spec.vram_gb_min,
        "recommended_gb": spec.vram_gb_recommended,
        "will_offload": VIDEO_ENGINE.vram_gb < spec.vram_gb_recommended,
        "can_quantize": VIDEO_ENGINE.vram_gb < spec.vram_gb_recommended,
    }


def format_vram_markdown(model_key: str, profile: str = "standard_5s") -> str:
    spec = get_model_spec(model_key)
    if not spec:
        return "VRAM estimada: —"
    est = estimate_vram_usage(model_key, profile)
    offload_txt = " · CPU Offload automático" if est["will_offload"] else " · Cabe direto na GPU"
    kind_txt = " · Modo Keyframe (1 quadro)" if spec.max_frames <= 1 else ""
    return (
        f"VRAM estimada: **~{est['estimated_gb']} GB** "
        f"(Mín: {spec.vram_gb_min} GB · Rec: {spec.vram_gb_recommended} GB{offload_txt}{kind_txt})"
    )


__all__ = [
    "VideoEngine",
    "VIDEO_ENGINE",
    "WAN",
    "LTX",
    "MODELS",
    "resolve",
    "release",
    "clean",
    "get_video_model_choices",
    "get_video_model_choices_filtered",
    "estimate_vram_usage",
    "format_vram_markdown",
    "ENABLE_TORCH_COMPILE",
    "ENABLE_8BIT_QUANTIZATION",
    "ENABLE_FLASH_ATTN2",
    "FORCE_FP16_VAE",
]
