"""Motores de vídeo otimizados V5.4 — Foco em Wan 2.2 e MiniMax H3 (ModularPipeline), pré-carga rápida, pré-download e LoRAs."""
import gc
import inspect
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from diffusers.utils import logging as diffusers_logging
import gradio as gr
import torch

from studio_core import BaseEngine, ENGINE, PERSIST_WEIGHTS, ui_log, weights_root
from studio_civitai import components, minimax_adapter, validate_transformer
from studio_guard import check_memory, place_minimax, memory, choose_plan
from studio_download import report, DOWNLOADS, generic_repo_folder, prepare_generic_repo, repo_ready
from studio_video_models import (
    QUALITY_PROFILES,
    VIDEO_MODELS,
    VideoModality,
    VideoModelFamily,
    VideoModelSpec,
    get_model_choices,
    get_model_choices_filtered,
    get_model_spec,
    resolve_model_key,
    resolve_profile_key,
)

diffusers_logging.set_verbosity_error()

# Constantes principais da V5.4
WAN = "wan22_ti2v_5b"
MINIMAX = "minimax_h3"
LTX = "ltx_video_2"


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
        raise gr.Error(f"Modelo '{name}' não encontrado no registry V5.4.")
    mode = "Imagem" if image else "Texto"
    entry = MODELS.get(key, {})
    if mode not in entry:
        raise gr.Error(
            f"{spec.display_name} não suporta {'Imagem → Vídeo' if image else 'Texto → Vídeo'}. "
            f"{'Remova a foto inicial' if image else 'Envie uma foto inicial'} ou troque de modelo."
        )
    return entry[mode]


# ============================================================
# PRÉ-DOWNLOAD EM DISCO DE MODELOS DE VÍDEO
# ============================================================

def video_model_folder(key_or_name: str) -> Path:
    spec = get_model_spec(key_or_name)
    repo = spec.repo_id if spec else key_or_name
    return generic_repo_folder(repo, weights_root(), subdir="video_hub")


def cached_video_model(key_or_name: str) -> bool:
    folder = video_model_folder(key_or_name)
    return folder.is_dir() and repo_ready(folder)


def download_video_model(key_or_name: str) -> str:
    """Pré-baixa todos os pesos necessários do modelo de vídeo para disco sem alocar GPU."""
    spec = get_model_spec(key_or_name)
    if not spec:
        raise ValueError(f"Modelo de vídeo desconhecido: {key_or_name}")
    folder = Path(
        prepare_generic_repo(
            spec.repo_id,
            weights_root(),
            subdir="video_hub",
            exclude_prefixes=spec.exclude_download_prefixes,
        )
    )
    manifest = json.loads((folder / ".ready.json").read_text(encoding="utf-8"))
    return f"{sum(manifest.values()) / 1e9:.2f} GB em disco"


# ============================================================
# CONFIGURAÇÕES GLOBAIS DE PERFORMANCE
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
    """Cria quantization_config compatível com Diffusers caso bitsandbytes esteja disponível."""
    try:
        import bitsandbytes  # noqa: F401
        from diffusers import BitsAndBytesConfig, PipelineQuantizationConfig

        bnb_cfg = BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0)
        pipe_q_cfg = PipelineQuantizationConfig(quant_mapping={"transformer": bnb_cfg})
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
# VIDEO ENGINE PRINCIPAL (V5.4)
# ============================================================

class VideoEngine(BaseEngine):
    """Engine de vídeo otimizado para Wan 2.2, MiniMax H3 (ModularPipeline), LTX 2.0 e HunyuanVideo."""

    def __init__(self):
        super().__init__()
        self.pipe = None
        self.components_manager = None
        self.variant = ""
        self.model_key: Optional[str] = None
        self.model_mode: Optional[bool] = None
        self.model_spec: Optional[VideoModelSpec] = None
        self.adapters: Tuple = ()
        self.peer = ENGINE
        ENGINE.peer = self

        self.economical = False
        self.use_torch_compile = ENABLE_TORCH_COMPILE
        self.use_8bit = ENABLE_8BIT_QUANTIZATION
        self.use_flash_attn2 = ENABLE_FLASH_ATTN2
        self.force_fp16_vae = FORCE_FP16_VAE

        ui_log(
            f"VideoEngine 5.4 inicializado: {self.gpu_name} ({self.vram_gb:.1f}GB) | "
            f"Compile: {self.use_torch_compile} | 8-bit: {self.use_8bit} | FlashAttn2: {self.use_flash_attn2}"
        )

    def get_status_text(self) -> str:
        if not self.model_key or not self.model_spec:
            return "Vídeo: nenhum modelo pré-carregado na GPU."
        spec = self.model_spec
        alloc = torch.cuda.memory_allocated(0) / (1024 ** 3) if torch.cuda.is_available() else 0
        res = torch.cuda.memory_reserved(0) / (1024 ** 3) if torch.cuda.is_available() else 0
        lora_info = f"{len(self.adapters)} LoRA(s)" if self.adapters else "Sem LoRA"
        mode_lbl = "T2VA + FL2VA" if spec.is_modular else ("I2V" if self.model_mode else "T2V")
        return (
            f"Vídeo ativo: {spec.display_name} ({mode_lbl}) · {lora_info} | "
            f"VRAM: {alloc:.2f}GB / {res:.2f}GB | "
            f"Base: {spec.default_resolution[0]}×{spec.default_resolution[1]} @ {spec.default_fps}fps"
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
            f"Opções aplicadas: Compile={self.use_torch_compile}, 8-bit={self.use_8bit}, "
            f"FlashAttn2={self.use_flash_attn2}, FP16 VAE={self.force_fp16_vae}"
        )

    def unload_all(self) -> str:
        if self.pipe is not None:
            if not self.variant and _MAX_CPU_CACHED_MODELS > 0 and self.model_key is not None and self.vram_gb >= 16 and not (self.model_spec and self.model_spec.is_modular):
                try:
                    self.pipe.to("cpu")
                    _manage_cpu_cache((self.model_key, bool(self.model_mode)), self.pipe)
                except Exception:
                    pass
            del self.pipe
            self.pipe = None
        if self.components_manager is not None:
            del self.components_manager
            self.components_manager = None

        self.variant = ""
        self.model_key = None
        self.model_mode = None
        self.model_spec = None
        self.adapters = ()
        clean()
        return "Motor de vídeo liberado e VRAM limpa."

    def _should_use_cpu_offload(self, spec: VideoModelSpec) -> bool:
        if self.dtype == torch.float32:
            return False
        if spec.is_modular or self.economical or memory()[0] < spec.vram_gb_recommended + 4 or spec.key in ("wan22_t2v_14b", "wan22_i2v_14b"):
            return True
        if self.vram_gb >= max(spec.vram_gb_recommended, 32):
            return False
        return True

    def _should_quantize(self, spec: VideoModelSpec) -> bool:
        return bool(self.use_8bit) and self.vram_gb < spec.vram_gb_recommended

    def _load_modular_minimax(self, df: Any, spec: VideoModelSpec, source_or_local: str, local_only: bool, cache_dir: Optional[str], variant=""):
        report("MiniMax H3 · lendo configuração")
        pipe = df.ModularPipeline.from_pretrained(source_or_local, local_files_only=local_only)
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else self.dtype
        # Carrega somente os componentes compartilhados por texto e quadros.
        workflow = pipe.blocks.get_workflow("fl2va")
        required = {item.name for item in workflow.expected_components if item.default_creation_method == "from_pretrained"}
        for name in sorted(required, key=lambda key: key in ("text_encoder", "transformer")):
            report("MiniMax H3 · " + name)
            if name == "transformer" and variant:
                tr = df.MiniMaxH3Transformer3DModel.from_single_file(
                    variant, config=source_or_local, subfolder="transformer", local_files_only=True, torch_dtype=dtype)
                pipe.update_components(transformer=tr)
            elif getattr(pipe, name, None) is None:
                pipe.load_components(names=[name], dtype=dtype, local_files_only=local_only)
            if getattr(pipe, name, None) is None:
                raise ValueError(f"Componente MiniMax ausente ou incompatível: {name}.")
            if memory()[2] < 2:
                raise MemoryError("RAM insuficiente durante a carga.")
        if torch.cuda.is_available():
            place_minimax(pipe, self.economical)
        report()
        return pipe

    def load_model(self, name: str, image_mode: bool = False, variant: str = "") -> Any:
        key = resolve_model_key(name)
        pipeline_class_name, _ = resolve(key, bool(image_mode))
        spec = get_model_spec(key)
        assert spec is not None

        if DOWNLOADS.busy(spec.repo_id):
            raise gr.Error(
                f"{spec.display_name} está sendo pré-baixado em segundo plano na Biblioteca. Aguarde concluir ou cancele o download."
            )

        # Se já está pré-carregado (MiniMax H3 modular serve ambos T2V e I2V sem recarga!)
        if self.pipe is not None and self.model_key == key and self.variant == variant:
            if spec.is_modular or self.model_mode == bool(image_mode):
                self.model_mode = bool(image_mode)
                return self.pipe
            # Conversão rápida em RAM para Wan 2.2 TI2V 5B (T2V <-> I2V) via from_pipe quando suportado
            try:
                import diffusers as df

                target_cls = getattr(df, pipeline_class_name, None)
                if target_cls is not None and hasattr(target_cls, "from_pipe"):
                    converted = target_cls.from_pipe(self.pipe)
                    if self._should_use_cpu_offload(spec) and torch.cuda.is_available():
                        converted.enable_model_cpu_offload()
                    self.pipe = converted
                    self.model_mode = bool(image_mode)
                    ui_log(f"[Pré-Carga Rápida] {spec.display_name} alternado em RAM para {'I2V' if image_mode else 'T2V'}.")
                    return self.pipe
            except Exception:
                pass

        if 0 < self.vram_gb < spec.vram_gb_min:
            ui_log(
                f"⚠ VRAM ({self.vram_gb:.1f}GB) abaixo do recomendado ({spec.vram_gb_min}GB) para {spec.display_name}; aplicando Offload.",
                "WARNING",
            )

        cache_key = (key, bool(image_mode))
        cached = None if variant else _get_cached_model(cache_key)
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

        local_dir = video_model_folder(key)
        has_local = local_dir.is_dir() and repo_ready(local_dir)
        import diffusers as df
        if spec.is_modular or spec.family == VideoModelFamily.WAN:
            if spec.is_modular:
                try:
                    from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import MiniMaxH3Blocks
                    from diffusers.hooks.group_offloading import apply_group_offloading
                    MiniMaxH3Blocks().get_workflow("fl2va")
                except Exception as exc:
                    raise gr.Error(f"MiniMax H3 indisponível neste ambiente: {exc}") from None
            if not hasattr(df, pipeline_class_name):
                raise gr.Error(f"Atualize Diffusers. Pipeline ausente: {pipeline_class_name}.")
            try:
                check_memory(spec)
                if variant:
                    if key not in (WAN, MINIMAX):
                        raise ValueError("Selecione Wan 2.2 5B ou MiniMax H3 para usar um transformer externo.")
                    validate_transformer(variant, spec.family.value)
                    local_dir = Path(components(spec.repo_id, "video_hub", spec.exclude_download_prefixes))
                    has_local = True
                if not has_local:
                    download_video_model(key)
                    has_local = repo_ready(local_dir)
                    if not has_local:
                        raise ValueError("Download incompleto. Retome na Biblioteca.")
                report("Carregando pesos locais")
            except ValueError as exc:
                raise gr.Error(str(exc)) from None
        source_path = str(local_dir) if has_local else spec.repo_id
        cache_dir = str(Path(weights_root()) / "video_hub")

        ui_log(
            f"Carregando modelo de vídeo: {spec.display_name} ({'cache local pré-baixado' if has_local else spec.repo_id})"
        )
        start_time = time.time()

        try:
            import diffusers as df

            pipe = None
            if spec.is_modular:
                pipe = self._load_modular_minimax(df, spec, source_path, has_local, cache_dir, variant)

            if pipe is None:
                pipeline_class = getattr(df, pipeline_class_name, None)
                if pipeline_class is None and spec.family == VideoModelFamily.LTX:
                    fallback_name = "LTXConditionPipeline" if image_mode else "LTXPipeline"
                    pipeline_class = getattr(df, fallback_name, None)
                pipeline_class = pipeline_class or df.DiffusionPipeline

                dtype = self.dtype
                load_kwargs: Dict[str, Any] = {
                    "torch_dtype": dtype,
                    "low_cpu_mem_usage": True,
                }
                if has_local:
                    load_kwargs["local_files_only"] = True
                else:
                    os.makedirs(cache_dir, exist_ok=True)
                    load_kwargs["cache_dir"] = cache_dir

                if variant:
                    load_kwargs["transformer"] = df.WanTransformer3DModel.from_single_file(
                        variant, config=source_path, subfolder="transformer", local_files_only=True, torch_dtype=dtype)
                if spec.vae_class and hasattr(df, spec.vae_class):
                    vae_class = getattr(df, spec.vae_class)
                    vae_dt = torch.float32 if self.dtype == torch.float32 else getattr(torch, spec.vae_dtype, dtype)
                    vae_kw: Dict[str, Any] = {
                        "subfolder": spec.vae_subfolder,
                        "torch_dtype": vae_dt,
                    }
                    if has_local:
                        vae_kw["local_files_only"] = True
                    else:
                        vae_kw["cache_dir"] = cache_dir
                    load_kwargs["vae"] = vae_class.from_pretrained(source_path, **vae_kw)
                    ui_log(f"VAE carregado: {spec.vae_class} ({vae_dt})")

                if spec.expand_timesteps:
                    load_kwargs["expand_timesteps"] = True

                if self._should_quantize(spec):
                    load_kwargs.update(_build_8bit_quantization_kwargs(dtype))

                ui_log("Inicializando pipeline de vídeo...")
                report("Montando pipeline de vídeo")
                pipe = pipeline_class.from_pretrained(source_path, **load_kwargs)
                report()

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

                use_offload = self._should_use_cpu_offload(spec)
                if self.economical and torch.cuda.is_available() and hasattr(pipe, "enable_sequential_cpu_offload"):
                    pipe.enable_sequential_cpu_offload()
                    ui_log("Modo econômico · transferência por camada")
                elif use_offload and torch.cuda.is_available() and hasattr(pipe, "enable_model_cpu_offload"):
                    pipe.enable_model_cpu_offload()
                    ui_log(f"CPU Offload habilitado ({self.vram_gb:.1f}GB VRAM)")
                elif torch.cuda.is_available() and hasattr(pipe, "to"):
                    pipe.to("cuda")
                    ui_log("Modelo carregado integralmente na GPU")
            else:
                use_offload = True

            if self.use_flash_attn2:
                pipe = _enable_flash_attention2(pipe)

            if self.use_torch_compile:
                pipe = _apply_torch_compile(pipe, use_offload=use_offload)

            report()
            self.pipe = pipe
            self.variant = variant
            self.model_key = key
            self.model_mode = bool(image_mode)
            self.model_spec = spec
            self.adapters = ()

            ui_log(f"Modelo de vídeo pronto em {time.time() - start_time:.1f}s (offload={use_offload})")
            return pipe

        except (torch.cuda.OutOfMemoryError, MemoryError, InterruptedError):
            self.unload_all()
            raise
        except gr.Error:
            self.unload_all()
            raise
        except Exception as exc:
            self.unload_all()
            if "out of memory" in str(exc).lower():
                raise MemoryError(str(exc)) from None
            raise gr.Error(f"Falha ao carregar {spec.display_name}: {exc}")

    def apply_lora(self, lora_path: str, weight: float, name: str = "") -> str:
        return self.apply_multiple_loras([(lora_path, weight, name or Path(lora_path).stem)])

    def apply_multiple_loras(self, loras: List[Tuple[str, float, str]]) -> str:
        if self.pipe is None:
            raise gr.Error("Pré-carregue ou inicie um modelo de vídeo primeiro.")
        target = tuple((str(p), float(w), str(n)) for p, w, n in loras if p and w and float(w) > 0)
        if self.adapters == target:
            if not target:
                return "Sem LoRA ativo."
            desc = " + ".join(f"{n} ({w:.2f})" for _, w, n in target)
            return f"✅ LoRAs ativas: {desc}"

        try:
            transformer = getattr(self.pipe, "transformer", None)
            modular = self.model_key == MINIMAX
            has_pipe_lora = not modular and hasattr(self.pipe, "load_lora_weights")

            if self.adapters:
                if has_pipe_lora and hasattr(self.pipe, "unload_lora_weights"):
                    self.pipe.unload_lora_weights()
                elif transformer is not None and hasattr(transformer, "unload_lora"):
                    transformer.unload_lora()
                self.adapters = ()

            if not target:
                return "LoRAs removidas."

            names = []
            weights = []
            for i, (path, weight, _name) in enumerate(target):
                adapter_name = f"lora_{i}"
                if modular:
                    minimax_adapter(self.pipe, path, adapter_name)
                elif has_pipe_lora:
                    self.pipe.load_lora_weights(
                        str(Path(path).parent),
                        weight_name=Path(path).name,
                        adapter_name=adapter_name,
                        local_files_only=True,
                    )
                elif transformer is not None and hasattr(transformer, "load_lora_adapter"):
                    transformer.load_lora_adapter(
                        str(Path(path).parent),
                        weight_name=Path(path).name,
                        adapter_name=adapter_name,
                        local_files_only=True,
                    )
                else:
                    raise ValueError("Pipeline ativo não expõe suporte a adaptadores LoRA.")
                if transformer is not None and adapter_name not in getattr(transformer, "peft_config", {}):
                    raise ValueError(f"{_name} não ativou o transformer selecionado.")
                names.append(adapter_name)
                weights.append(weight)

            if names:
                if has_pipe_lora and hasattr(self.pipe, "set_adapters"):
                    self.pipe.set_adapters(names, adapter_weights=weights)
                elif transformer is not None and hasattr(transformer, "set_adapters"):
                    transformer.set_adapters(names, weights=weights)

            self.adapters = target
            desc = " + ".join(f"{n} ({w:.2f})" for _, w, n in target)
            ui_log(f"LoRAs de vídeo aplicadas: {desc}")
            return f"✅ LoRAs ativas: {desc}"
        except (MemoryError, torch.cuda.OutOfMemoryError):
            self.unload_all()
            raise
        except Exception as exc:
            self.unload_all()
            raise gr.Error(f"Falha ao aplicar LoRAs de vídeo: {exc}")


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
    frames = max(int(profile_data.get("frames", 121)), spec.min_frames)
    frame_factor = (frames / 121.0) ** 0.35
    estimated = round(max(base_vram * (eff_scale ** 0.8) * frame_factor, 8.0), 1)
    return {
        "estimated_gb": estimated,
        "min_gb": spec.vram_gb_min,
        "recommended_gb": spec.vram_gb_recommended,
        "will_offload": spec.is_modular or VIDEO_ENGINE.vram_gb < spec.vram_gb_recommended,
        "can_quantize": VIDEO_ENGINE.vram_gb < spec.vram_gb_recommended,
        "is_preloaded": VIDEO_ENGINE.model_key == spec.key and VIDEO_ENGINE.pipe is not None,
        "is_cached": cached_video_model(spec.key),
    }


def format_vram_markdown(model_key: str, profile: str = "standard_5s") -> str:
    spec = get_model_spec(model_key)
    if not spec:
        return "VRAM estimada: —"
    est = estimate_vram_usage(model_key, profile)
    profile_key = resolve_profile_key(profile)
    profile_data = QUALITY_PROFILES.get(profile_key, QUALITY_PROFILES["standard_5s"])
    scale = profile_data.get("resolution_scale", 1)
    w, h = spec.hd_resolution if profile_key.startswith("hd_") else [int(x * scale) for x in spec.default_resolution]
    n = min(spec.max_frames, max(spec.min_frames, profile_data.get("seconds", 5) * spec.default_fps + 1))
    _, plan = choose_plan(spec, w, h, n, est["is_preloaded"])
    state = "Pré-carregado" if est["is_preloaded"] else ("Em disco" if est["is_cached"] else "Sob demanda")
    return f"**{state}** · {plan}"



__all__ = [
    "VideoEngine",
    "VIDEO_ENGINE",
    "WAN",
    "MINIMAX",
    "LTX",
    "MODELS",
    "resolve",
    "release",
    "clean",
    "video_model_folder",
    "cached_video_model",
    "download_video_model",
    "get_video_model_choices",
    "get_video_model_choices_filtered",
    "estimate_vram_usage",
    "format_vram_markdown",
    "ENABLE_TORCH_COMPILE",
    "ENABLE_8BIT_QUANTIZATION",
    "ENABLE_FLASH_ATTN2",
    "FORCE_FP16_VAE",
]
