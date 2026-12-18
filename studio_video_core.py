"""Motores de vídeo otimizados — suporte multi-modelo, quantização, compilação, offload inteligente."""
import gc
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import torch
import gradio as gr
from diffusers.utils import logging as diffusers_logging

from studio_core import BaseEngine, ui_log, PERSIST_WEIGHTS, weights_root, ENGINE
from studio_video_models import (
    VIDEO_MODELS, QUALITY_PROFILES, CAMERA_PRESETS, NEGATIVE_PRESETS,
    VideoModelFamily, VideoModality, VideoModelSpec,
    get_model_spec, get_model_choices, get_profile_steps, get_profile_frames,
    get_profile_resolution_scale, compose_camera_prompt, get_negative_prompt,
    validate_lora_compatibility,
)

# Silenciar logs verbosos do diffusers
diffusers_logging.set_verbosity_error()

# ============================================================
# CONFIGURAÇÕES GLOBAIS DE PERFORMANCE
# ============================================================

# Cache de modelos em CPU (LRU max 2)
_MODEL_CPU_CACHE: Dict[str, Any] = {}
_MODEL_CACHE_ORDER: List[str] = []
_MAX_CPU_CACHED_MODELS = 2
_CACHE_LOCK = threading.Lock()

# Flags de otimização (configuráveis via UI)
ENABLE_TORCH_COMPILE = True
ENABLE_8BIT_QUANTIZATION = True
ENABLE_FLASH_ATTN2 = True
FORCE_FP16_VAE = False

def clean():
    """Limpeza agressiva de memória."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def _offload_model_to_cpu(model, keep_modules: List[str] = None):
    """Move modelo para CPU mantendo módulos específicos em GPU."""
    keep = set(keep_modules or [])
    for name, module in model.named_children():
        if name not in keep:
            module.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _apply_torch_compile(model, backend: str = "inductor", mode: str = "reduce-overhead"):
    """Aplica torch.compile aos componentes principais."""
    if not ENABLE_TORCH_COMPILE:
        return model
    
    try:
        # Compilar transformer (maior ganho)
        if hasattr(model, "transformer") and model.transformer is not None:
            model.transformer = torch.compile(
                model.transformer, backend=backend, mode=mode, fullgraph=False
            )
            ui_log(f"[Compile] Transformer compilado com {backend}/{mode}")
        
        # Compilar text_encoder se existir
        if hasattr(model, "text_encoder") and model.text_encoder is not None:
            model.text_encoder = torch.compile(
                model.text_encoder, backend=backend, mode=mode, fullgraph=False
            )
        
        if hasattr(model, "text_encoder_2") and model.text_encoder_2 is not None:
            model.text_encoder_2 = torch.compile(
                model.text_encoder_2, backend=backend, mode=mode, fullgraph=False
            )
        
        # VAE opcional (pode causar problemas com tiling)
        if hasattr(model, "vae") and model.vae is not None and FORCE_FP16_VAE:
            model.vae = torch.compile(model.vae, backend=backend, mode=mode)
            
    except Exception as e:
        ui_log(f"[Compile] Falha na compilação: {e}", "WARNING")
    
    return model


def _apply_8bit_quantization(model, threshold: float = 6.0):
    """Aplica quantização 8-bit via bitsandbytes."""
    if not ENABLE_8BIT_QUANTIZATION:
        return model
    
    try:
        import bitsandbytes as bnb
        from diffusers.quantization import BitsAndBytesConfig
        
        # Quantizar transformer (maior economia de VRAM)
        if hasattr(model, "transformer") and model.transformer is not None:
            quantization_config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_threshold=threshold,
                llm_int8_has_fp16_weight=False,
            )
            model.transformer = bnb.nn.Linear8bitLt.from_float(
                model.transformer, quantization_config
            )
            ui_log("[Quantization] Transformer quantizado para 8-bit")
        
    except ImportError:
        ui_log("[Quantization] bitsandbytes não instalado, pulando quantização", "WARNING")
    except Exception as e:
        ui_log(f"[Quantization] Falha: {e}", "WARNING")
    
    return model


def _enable_flash_attention2(model):
    """Habilita Flash Attention 2 se disponível."""
    if not ENABLE_FLASH_ATTN2:
        return model
    
    try:
        from diffusers.models.attention_processor import FlashAttnProcessor2_0
        
        if hasattr(model, "transformer") and model.transformer is not None:
            model.transformer.set_attn_processor(FlashAttnProcessor2_0())
            ui_log("[FlashAttn2] Habilitado no transformer")
        
        # Tentar em outros componentes
        for name in ["text_encoder", "text_encoder_2"]:
            if hasattr(model, name) and getattr(model, name) is not None:
                comp = getattr(model, name)
                if hasattr(comp, "set_attn_processor"):
                    comp.set_attn_processor(FlashAttnProcessor2_0())
                    ui_log(f"[FlashAttn2] Habilitado no {name}")
                    
    except ImportError:
        ui_log("[FlashAttn2] xformers/flash-attn não disponível", "WARNING")
    except Exception as e:
        ui_log(f"[FlashAttn2] Falha: {e}", "WARNING")
    
    return model


def _manage_cpu_cache(model_key: str, model_obj: Any):
    """Gerencia cache LRU de modelos em CPU."""
    global _MODEL_CPU_CACHE, _MODEL_CACHE_ORDER
    
    with _CACHE_LOCK:
        if model_key in _MODEL_CPU_CACHE:
            # Mover para final (mais recente)
            _MODEL_CACHE_ORDER.remove(model_key)
            _MODEL_CACHE_ORDER.append(model_key)
            return
        
        # Adicionar novo
        _MODEL_CPU_CACHE[model_key] = model_obj
        _MODEL_CACHE_ORDER.append(model_key)
        
        # Evict se exceder limite
        while len(_MODEL_CACHE_ORDER) > _MAX_CPU_CACHED_MODELS:
            oldest = _MODEL_CACHE_ORDER.pop(0)
            if oldest in _MODEL_CPU_CACHE:
                del _MODEL_CPU_CACHE[oldest]
                ui_log(f"[Cache] Modelo removido do cache CPU: {oldest}")


def _get_cached_model(model_key: str) -> Optional[Any]:
    """Recupera modelo do cache CPU."""
    with _CACHE_LOCK:
        if model_key in _MODEL_CPU_CACHE:
            # Mover para final
            _MODEL_CACHE_ORDER.remove(model_key)
            _MODEL_CACHE_ORDER.append(model_key)
            return _MODEL_CPU_CACHE[model_key]
    return None


# ============================================================
# VIDEO ENGINE PRINCIPAL
# ============================================================

class VideoEngine(BaseEngine):
    """Engine de vídeo com suporte multi-modelo, otimizações e gerenciamento de VRAM."""
    
    def __init__(self):
        super().__init__()
        self.pipe = None
        self.model_key: Optional[str] = None
        self.model_spec: Optional[VideoModelSpec] = None
        self.adapters: Tuple = ()
        self.peer = ENGINE
        ENGINE.peer = self
        
        # Configurações de performance (podem ser alteradas via UI)
        self.use_torch_compile = ENABLE_TORCH_COMPILE
        self.use_8bit = ENABLE_8BIT_QUANTIZATION
        self.use_flash_attn2 = ENABLE_FLASH_ATTN2
        self.force_fp16_vae = FORCE_FP16_VAE
        
        ui_log(f"VideoEngine inicializado: {self.gpu_name} ({self.vram_gb:.1f}GB) | "
               f"Compile: {self.use_torch_compile} | 8-bit: {self.use_8bit} | FlashAttn2: {self.use_flash_attn2}")
    
    def get_status_text(self) -> str:
        if not self.model_key:
            return "Vídeo: nenhum modelo carregado."
        
        spec = self.model_spec
        alloc = torch.cuda.memory_allocated(0) / (1024 ** 3) if torch.cuda.is_available() else 0
        res = torch.cuda.memory_reserved(0) / (1024 ** 3) if torch.cuda.is_available() else 0
        
        lora_info = f"{len(self.adapters)} LoRA(s)" if self.adapters else "Sem LoRA"
        
        return (f"Vídeo · {spec.display_name} · {lora_info}\n"
                f"VRAM: {alloc:.2f}GB alocada / {res:.2f}GB reservada (Total: {self.vram_gb:.1f}GB)\n"
                f"Resolução: {spec.default_resolution[0]}x{spec.default_resolution[1]} @ {spec.default_fps}fps\n"
                f"Otimizações: Compile={'✓' if self.use_torch_compile else '✗'} "
                f"8-bit={'✓' if self.use_8bit else '✗'} FlashAttn2={'✓' if self.use_flash_attn2 else '✗'}")
    
    def set_performance_options(
        self,
        torch_compile: bool = None,
        quantize_8bit: bool = None,
        flash_attn2: bool = None,
        fp16_vae: bool = None,
    ):
        """Atualiza opções de performance (requer reload do modelo)."""
        changed = False
        if torch_compile is not None and torch_compile != self.use_torch_compile:
            self.use_torch_compile = torch_compile
            changed = True
        if quantize_8bit is not None and quantize_8bit != self.use_8bit:
            self.use_8bit = quantize_8bit
            changed = True
        if flash_attn2 is not None and flash_attn2 != self.use_flash_attn2:
            self.use_flash_attn2 = flash_attn2
            changed = True
        if fp16_vae is not None and fp16_vae != self.force_fp16_vae:
            self.force_fp16_vae = fp16_vae
            changed = True
        
        if changed and self.pipe is not None:
            ui_log("Opções de performance alteradas — recarregue o modelo para aplicar.")
        
        return f"Opções atualizadas. Reinicie o modelo para aplicar: Compile={self.use_torch_compile}, 8-bit={self.use_8bit}, FlashAttn2={self.use_flash_attn2}, FP16 VAE={self.force_fp16_vae}"
    
    def unload_all(self) -> str:
        """Descarrega tudo e limpa cache."""
        if self.pipe is not None:
            # Tentar mover para cache CPU antes de deletar
            if self.model_key and self.vram_gb >= 16:
                try:
                    self.pipe.to("cpu")
                    _manage_cpu_cache(self.model_key, self.pipe)
                    ui_log(f"[Cache] Modelo movido para cache CPU: {self.model_key}")
                except Exception:
                    pass
            
            del self.pipe
            self.pipe = None
        
        self.model_key = None
        self.model_spec = None
        self.adapters = ()
        clean()
        return "Motor de vídeo liberado. Modelo movido para cache CPU se houver espaço."
    
    def _should_use_cpu_offload(self, spec: VideoModelSpec) -> bool:
        """Determina se deve usar CPU offload baseado na VRAM disponível."""
        if self.vram_gb >= spec.vram_gb_recommended:
            return False
        if self.vram_gb >= spec.vram_gb_min:
            return True
        # Mesmo abaixo do mínimo, tentar com offload agressivo
        return True
    
    def _should_quantize(self, spec: VideoModelSpec) -> bool:
        """Determina se deve quantizar para 8-bit."""
        return self.use_8bit and self.vram_gb < spec.vram_gb_recommended
    
    def load_model(self, name: str, image_mode: bool = False) -> Any:
        """Carrega modelo com otimizações completas."""
        spec = get_model_spec(name)
        if not spec:
            raise gr.Error(f"Modelo '{name}' não encontrado no registry.")
        
        # Verificar modalidade
        modality = VideoModality.I2V if image_mode else VideoModality.T2V
        if modality not in spec.modalities:
            raise gr.Error(f"{spec.display_name} não suporta {'Image-to-Video' if image_mode else 'Text-to-Video'}.")
        
        # Verificar VRAM mínima (aviso, não bloqueio)
        if self.vram_gb < spec.vram_gb_min:
            ui_log(f"⚠ VRAM ({self.vram_gb:.1f}GB) abaixo do mínimo recomendado ({spec.vram_gb_min}GB) para {spec.display_name}", "WARNING")
        
        # Verificar cache CPU
        cached = _get_cached_model(name)
        if cached is not None:
            self.claim_gpu()
            self.pipe = cached
            self.model_key = name
            self.model_spec = spec
            ui_log(f"[Cache] Modelo restaurado do CPU cache: {name}")
            
            # Mover para GPU se houver VRAM
            if not self._should_use_cpu_offload(spec):
                self.pipe.to("cuda")
                ui_log(f"[Cache] Modelo movido para GPU")
            return self.pipe
        
        # Carregar novo modelo
        self.claim_gpu()
        
        # Descarregar modelo anterior se existir
        if self.pipe is not None:
            self.unload_all()
        
        ui_log(f"Carregando modelo: {spec.display_name} ({spec.repo_id})")
        start_time = time.time()
        
        try:
            import diffusers as df
            
            # Determinar classe do pipeline
            if image_mode:
                pipeline_class_name = spec.pipeline_class_i2v or spec.pipeline_class_ti2v or spec.pipeline_class_t2v
            else:
                pipeline_class_name = spec.pipeline_class_t2v
            
            pipeline_class = getattr(df, pipeline_class_name)
            
            # Configurações de dtype
            dtype = torch.float16 if "2b" in name.lower() or "2B" in name else self.dtype
            
            load_kwargs = {
                "torch_dtype": dtype,
                "low_cpu_mem_usage": True,
            }
            
            # Cache directory
            if PERSIST_WEIGHTS:
                load_kwargs["cache_dir"] = str(Path(weights_root()) / "video_hub")
            
            # VAE específico para Wan
            if spec.vae_class:
                vae_class = getattr(df, spec.vae_class)
                load_kwargs["vae"] = vae_class.from_pretrained(
                    spec.repo_id,
                    subfolder=spec.vae_subfolder,
                    torch_dtype=getattr(torch, spec.vae_dtype),
                    cache_dir=load_kwargs.get("cache_dir"),
                )
                ui_log(f"VAE carregado: {spec.vae_class} ({spec.vae_dtype})")
            
            # Expand timesteps para Wan 5B TI2V
            if spec.expand_timesteps:
                load_kwargs["expand_timesteps"] = True
            
            # Carregar pipeline
            ui_log("Baixando/carregando pesos...")
            pipe = pipeline_class.from_pretrained(spec.repo_id, **load_kwargs)
            
            # Scheduler
            scheduler_class = getattr(df, spec.scheduler_class)
            pipe.scheduler = scheduler_class.from_config(
                pipe.scheduler.config, **spec.scheduler_config
            )
            
            # VAE tiling/slicing
            if hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()
            if hasattr(pipe.vae, "enable_slicing"):
                pipe.vae.enable_slicing()
            
            # Otimizações de performance
            pipe = _apply_torch_compile(pipe) if self.use_torch_compile else pipe
            pipe = _apply_8bit_quantization(pipe) if self._should_quantize(spec) else pipe
            pipe = _enable_flash_attention2(pipe) if self.use_flash_attn2 else pipe
            
            # FP16 VAE forçado (apenas T4/float16)
            if self.force_fp16_vae and self.dtype == torch.float16:
                pipe.vae.to(dtype=torch.float16)
                if hasattr(pipe.vae, "config"):
                    pipe.vae.config.force_upcast = False
                ui_log("VAE forçado para FP16 (modo rápido T4)")
            
            # Device placement
            use_offload = self._should_use_cpu_offload(spec)
            if use_offload:
                pipe.enable_model_cpu_offload()
                ui_log(f"CPU Offload habilitado (VRAM: {self.vram_gb:.1f}GB < {spec.vram_gb_recommended}GB recomendado)")
            else:
                pipe.to("cuda")
                ui_log("Modelo carregado totalmente na GPU")
            
            self.pipe = pipe
            self.model_key = name
            self.model_spec = spec
            
            elapsed = time.time() - start_time
            ui_log(f"Modelo pronto em {elapsed:.1f}s (offload={use_offload})")
            
            return pipe
            
        except torch.cuda.OutOfMemoryError:
            self.unload_all()
            raise gr.Error(f"VRAM insuficiente para {spec.display_name}. Tente modelo menor ou ative quantização 8-bit.")
        except Exception as e:
            self.unload_all()
            raise gr.Error(f"Falha ao carregar {spec.display_name}: {e}")
    
    def apply_lora(self, lora_path: str, weight: float, name: str = "") -> str:
        """Aplica LoRA com validação de compatibilidade."""
        if self.pipe is None:
            raise gr.Error("Carregue um modelo antes de aplicar LoRA.")
        
        # Validar compatibilidade via metadados
        from safetensors import safe_open
        try:
            with safe_open(lora_path, framework="pt", device="cpu") as f:
                metadata = f.metadata() or {}
            
            lora_meta = {
                "family": metadata.get("ss_base_model_version", "") or metadata.get("modelspec.base_model", ""),
                "base_model_hint": metadata.get("ss_sd_model_name", "") or metadata.get("modelspec.base_model", ""),
                "compatible_modalities": [],  # Seria extraído do metadata se disponível
                "variant": "",
            }
            
            ok, msg = validate_lora_compatibility(lora_meta, self.model_key)
            if not ok:
                raise gr.Error(f"LoRA incompatível: {msg}")
        except Exception as e:
            ui_log(f"[LoRA] Não foi possível validar metadados: {e}", "WARNING")
        
        # Aplicar LoRA
        try:
            if self.adapters:
                self.pipe.unload_lora_weights()
            
            adapter_name = f"lora_{len(self.adapters)}"
            self.pipe.load_lora_weights(
                str(Path(lora_path).parent),
                weight_name=Path(lora_path).name,
                adapter_name=adapter_name,
                local_files_only=True,
            )
            
            if weight != 1.0:
                self.pipe.set_adapters([adapter_name], adapter_weights=[weight])
            
            self.adapters = self.adapters + ((lora_path, weight, name or adapter_name),)
            ui_log(f"LoRA aplicada: {name or Path(lora_path).name} (peso: {weight})")
            return f"✅ LoRA ativa: {name or Path(lora_path).name} @ {weight}"
            
        except Exception as e:
            self.unload_all()
            raise gr.Error(f"Falha ao aplicar LoRA: {e}")
    
    def apply_multiple_loras(self, loras: List[Tuple[str, float, str]]) -> str:
        """Aplica múltiplas LoRAs de uma vez."""
        if self.pipe is None:
            raise gr.Error("Carregue um modelo primeiro.")
        
        try:
            if self.adapters:
                self.pipe.unload_lora_weights()
            
            names = []
            weights = []
            for i, (path, weight, name) in enumerate(loras):
                adapter_name = f"lora_{i}"
                self.pipe.load_lora_weights(
                    str(Path(path).parent),
                    weight_name=Path(path).name,
                    adapter_name=adapter_name,
                    local_files_only=True,
                )
                names.append(adapter_name)
                weights.append(weight)
            
            if names:
                self.pipe.set_adapters(names, adapter_weights=weights)
            
            self.adapters = tuple(loras)
            desc = " + ".join(f"{n} ({w:.2f})" for _, w, n in loras)
            ui_log(f"LoRAs aplicadas: {desc}")
            return f"✅ LoRAs ativas: {desc}"
            
        except Exception as e:
            self.unload_all()
            raise gr.Error(f"Falha ao aplicar LoRAs: {e}")


# Instância global
VIDEO_ENGINE = VideoEngine()


# ============================================================
# FUNÇÕES DE CONVENIÊNCIA
# ============================================================

def release():
    return VIDEO_ENGINE.unload_all()


def get_video_model_choices() -> List[Tuple[str, str]]:
    return get_model_choices()


def get_video_model_choices_filtered(
    modality: Optional[VideoModality] = None,
    family: Optional[VideoModelFamily] = None,
    exclude_experimental: bool = False,
    min_vram: int = 0,
) -> List[Tuple[str, str]]:
    from studio_video_models import get_model_choices_filtered
    return get_model_choices_filtered(modality, family, exclude_experimental, min_vram)


def estimate_vram_usage(model_key: str, profile: str, resolution_scale: float = 1.0) -> Dict[str, float]:
    """Estima uso de VRAM para configuração."""
    spec = get_model_spec(model_key)
    if not spec:
        return {"error": "Modelo não encontrado"}
    
    profile_data = QUALITY_PROFILES.get(profile, QUALITY_PROFILES["standard_5s"])
    base_vram = spec.vram_gb_min
    
    # Ajustar por resolução
    scale_factor = resolution_scale ** 2
    # Ajustar por frames
    frames = profile_data["frames"]
    frame_factor = frames / 121  # base 5s
    
    estimated = base_vram * scale_factor * (frame_factor ** 0.5)
    
    return {
        "estimated_gb": round(estimated, 1),
        "recommended_gb": spec.vram_gb_recommended,
        "will_offload": estimated > spec.vram_gb_recommended,
        "can_quantize": estimated > spec.vram_gb_recommended,
    }


# ============================================================
# EXPORTS
# ============================================================

__all__ = [
    "VideoEngine",
    "VIDEO_ENGINE",
    "release",
    "clean",
    "get_video_model_choices",
    "get_video_model_choices_filtered",
    "estimate_vram_usage",
    "ENABLE_TORCH_COMPILE",
    "ENABLE_8BIT_QUANTIZATION",
    "ENABLE_FLASH_ATTN2",
    "FORCE_FP16_VAE",
]