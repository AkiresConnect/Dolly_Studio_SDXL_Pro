# Dolly Studio 4.0 — Gerador de Imagens e Vídeos Unificado

## Visão Geral

Dolly Studio 4.0 é uma interface Gradio completa para geração de **imagens (SDXL)** e **vídeos (múltiplos modelos)** com biblioteca unificada, gerenciamento de VRAM, cross-modal workflows e ferramentas avançadas.

## Funcionalidades Principais

### 🎨 Geração de Imagens (SDXL)
- **6 Abas dedicadas**: Criar, Editar & Inpaint, Referência (IP-Adapter), Composição Multi-Sujeito, Biblioteca, Sistema
- **Modelos nativos**: Juggernaut XL v9, RealVisXL v4, Animagine XL 3.1 + checkpoints customizados
- **LoRAs simultâneas**: Até 4 LoRAs com pesos individuais e triggers automáticos
- **Prompt Engineering estruturado**: Personagem, Ação, Ambiente, Detalhes técnicos + Assistants (Estilo, Câmera, Iluminação, Cenário)
- **Tradução PT→EN automática** em lote com cache
- **Face Fix** (Inpaint frame-by-frame), **IP-Adapter** (Plus-Face/Plus), **Multi-Subject Composer**
- **Recipes/Configurações** salvas em JSON + Backup ZIP portátil

### 🎬 Geração de Vídeos (Multi-Modelo)
- **7 Modelos suportados**: Wan 2.2 (5B/14B), CogVideoX (2B/5B), LTX Video (0.9.5/2.0), HunyuanVideo, Krea 2, MiniMax H3
- **Modalidades**: Text-to-Video, Image-to-Video, Text+Image-to-Video (TI2V)
- **Camera Presets**: 20+ movimentos de câmera injetados no prompt
- **Perfis de Qualidade**: Prévia 1s → HD 10s com steps/resolução otimizados por modelo
- **A/B Comparison**: Negativos diferentes ou Sem/Com LoRA (mesma seed)
- **Keyframe Conditioning**: Primeiro/último frame (LTX), First frame (Wan, CogVideoX)
- **IP-Adapter para vídeo** (Wan, CogVideoX)
- **Face Fix** frame-by-frame
- **Pós-processamento FFmpeg**: Upscale Lanczos 2×/4× + Interpolação 24→60fps
- **Benchmark automatizado** multi-modelo/perfil com CSV
- **LoRA Browser** integrado (busca Civitai + Hugging Face)

### 🔄 Cross-Modal Workflows
- **Imagem → Vídeo**: Galeria da Aba 1 → "Enviar para Vídeo" → Image-to-Video
- **Vídeo → Edição**: Frame extraído → Aba Editar → Inpaint/Img2Img
- **Edição → Vídeo**: Imagem editada → "Animar Edição" → Video I2V
- **Configurações compartilhadas**: JSON com `media_type` distinguindo imagem/vídeo

### 📚 Biblioteca Unificada
- **Checkpoints** (Imagem + Vídeo) com validação automática
- **LoRAs Imagem** (SDXL/Illustrious/NoobAI/Pony) + **LoRAs Vídeo** (Wan/CogVideoX/LTX/Hunyuan/Krea/MiniMax)
- **Compatibilidade automática** por família + variante + modalidade
- **Import/Export ZIP** com merge inteligente
- **Download queue** assíncrona em background

### ⚡ Otimizações de Performance
- **torch.compile** (inductor, reduce-overhead) no transformer/text_encoder
- **Quantização 8-bit** (bitsandbytes) para VRAM < recomendada
- **Flash Attention 2** via xformers
- **CPU Offload inteligente** (sequencial por bloco)
- **Cache LRU em CPU** (mantém 2 modelos quentes)
- **VAE tiling/slicing** + FP16-fix opcional para T4

## Instalação Rápida (Colab)

```python
# No Colab Pro (A100 40GB recomendado para vídeo):
LINK_PUBLICO = True
VIDEOS_NO_DRIVE = True  # Opcional: persiste vídeos no Drive
PESOS_NO_DRIVE = True   # Opcional: persiste pesos no Drive
MONTAR_GOOGLE_DRIVE = True
```

Execute a célula do notebook `Dolly_Studio_4.0_Colab.ipynb` — ele monta Drive, carrega secrets (CIVITAI_TOKEN, CIVITAI_RED_TOKEN), instala dependências e lança a UI.

## Estrutura de Arquivos

```
Dolly_Studio_4.0/
├── Launcher.ipynb                    # Entry point Colab
├── requirements.txt                  # Dependências
├── studio_core.py                    # BaseEngine, StudioEngine, logging, jobs, download, validação
├── studio_pipelines.py               # run_txt2img, run_edit, run_ip, run_multi (imagem)
├── studio_library.py                 # Biblioteca unificada (checkpoints, LoRAs img/vid, presets, recipes)
├── studio_presets.py                 # Style/Camera/Lighting/Environment presets (imagem)
├── studio_download.py                # DownloadQueue, fetch com retomada, prepare_repo
├── studio_storage.py                 # save_output_image/video, create_batch_zip, backup atômico
├── studio_ui.py                      # UI principal (7 abas) + eventos
├── studio_video_core.py              # VideoEngine, otimizações, registry de modelos
├── studio_video_pipelines.py         # run_txt2video, run_img2video, run_ti2video, face_fix, keyframe, IP-Adapter
├── studio_video_presets.py           # Profiles, cameras, negatives, templates (vídeo)
├── studio_video_library.py           # Registro/validação LoRAs vídeo, import URL
├── studio_video_ui.py                # Aba Vídeo (Criar, Histórico, Ferramentas, LoRA Browser)
├── studio_video_tools.py             # Export FFmpeg, Benchmark, Keyframes, Comparison Grid
├── studio_video_models.py            # Registry completo de modelos de vídeo (dataclasses)
├── studio_video_search.py            # Busca Civitai/HF LoRAs + download/registro 1-clique
├── studio_wildcards.py               # Sistema de wildcards __name__ + UI browser
├── requirements.txt
└── README.md
```

## Modelos de Vídeo Suportados

| Modelo | Família | Modalidades | VRAM Mín | VRAM Rec | Resolução Base | FPS | Status |
|--------|---------|-------------|----------|----------|----------------|-----|--------|
| Wan 2.2 TI2V 5B | Wan | T2V, I2V, TI2V | 16GB | 24GB | 832×480 | 24 | ✅ Produção |
| Wan 2.2 T2V 14B | Wan | T2V | 32GB | 48GB | 1280×704 | 24 | 🧪 Experimental |
| Wan 2.2 I2V 14B | Wan | I2V | 32GB | 48GB | 1280×704 | 24 | 🧪 Experimental |
| CogVideoX 2B | CogVideoX | T2V | 12GB | 16GB | 720×480 | 8 | ✅ Rápido |
| CogVideoX 5B | CogVideoX | T2V | 16GB | 24GB | 720×480 | 8 | ✅ Equilibrado |
| CogVideoX 5B I2V | CogVideoX | I2V | 16GB | 24GB | 720×480 | 8 | ✅ |
| LTX Video 0.9.5 | LTX | T2V, I2V, Control | 12GB | 16GB | 768×512 | 24 | ⚡ Mais rápido |
| LTX Video 2.0 | LTX | T2V, I2V, Control | 12GB | 24GB | 768×512 | 24 | 🧪 Experimental |
| HunyuanVideo | Hunyuan | T2V | 48GB | 80GB | 1280×720 | 24 | 🏆 SOTA |
| Krea 2 | Krea | T2V, I2V | 24GB | 40GB | 1024×576 | 24 | 🧪 Experimental |
| MiniMax H3 | MiniMax | T2V, I2V | 24GB | 40GB | 1280×720 | 24 | 🧪 Experimental |

> **Nota**: FLUX.1, FLUX.2, Qwen Image, Z-Image Turbo são modelos de **imagem** incluídos para geração de keyframes/init frames de alta qualidade, não geração de vídeo nativa.

## LoRAs de Vídeo — Como Encontrar

No **Civitai**, filtre por **Tipo: LoRA** e busque:

| Modelo Alvo | Termo de Busca |
|-------------|----------------|
| Wan 2.2 5B | `Wan 2.2 TI2V 5B` |
| Wan 2.2 14B T2V | `Wan 2.2 T2V 14B` |
| Wan 2.2 14B I2V | `Wan 2.2 I2V 14B` |
| CogVideoX 2B | `CogVideoX 2B` |
| CogVideoX 5B | `CogVideoX 5B` |
| CogVideoX 5B I2V | `CogVideoX 5B I2V` |
| LTX Video | `LTX Video 0.9.5` |
| HunyuanVideo | `HunyuanVideo` |

No **Hugging Face**, busque por `library:diffusers video lora` + nome do modelo.

## Wildcards — Sintaxe

```
__wildcard__           → 1 item aleatório
__wildcard:3__         → 3 itens únicos
__wildcard:3:repeat__  → 3 itens (podem repetir)
__category/wildcard__  → Suporte a subpastas
{var:nome}             → Variável definida via set_variable()
```

Arquivos em `wildcards/` (`.txt` ou `.csv` com `item::peso`).

## Benchmark Automatizado

Aba **Vídeo → Ferramentas → Benchmark**:
- Selecione modelos + perfis
- Define prompt + seed fixa
- Executa em sequência na GPU
- Gera CSV com: tempo, VRAM, passos, FPS, arquivo
- Avaliação manual de qualidade

## Pós-Processamento FFmpeg

Aba **Vídeo → Ferramentas → Exportar**:
- **Upscale**: Lanczos 2×, 3×, 4×
- **Interpolação**: 30, 48, 60, 120 FPS (minterpolate mci/aobmc/bidir)
- Processamento em CPU, original preservado

## Requisitos de Hardware

| Uso | GPU Mínima | GPU Recomendada |
|-----|------------|-----------------|
| Imagens SDXL (T4) | T4 16GB | L4 24GB |
| Wan 5B / CogVideoX 5B | T4 16GB (offload) | A100 40GB |
| Wan 14B / HunyuanVideo | A100 40GB | A100 80GB / H100 |
| LTX Video / CogVideoX 2B | T4 16GB | L4 24GB |

## Secrets do Colab (Opcionais)

Configure em **Colab → Secrets**:
- `CIVITAI_TOKEN` — API Key civitai.com
- `CIVITAI_RED_TOKEN` — API Key civitai.red

São carregados automaticamente no launcher.

## Licença

Código: MIT
Modelos: Respeitem licenças originais (Apache 2.0 para Wan, CogVideoX, LTX, Hunyuan, etc.)

---

**Versão 4.0** — Dezembro 2024  
Desenvolvido com ❤️ para a comunidade de IA generativa.