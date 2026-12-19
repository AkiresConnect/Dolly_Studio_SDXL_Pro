# Dolly Studio 5.2 — Imagem & Vídeo Unificado e Otimizado

## Novidades da Versão 5.2

- **Foco Máximo em Vídeo (`Wan 2.2` & `MiniMax H3`)**:
  - **Wan 2.2** (`TI2V 5B`, `T2V 14B`, `I2V 14B`) e **MiniMax H3** (`ModularPipeline` com vídeo + trilha sonora estéreo sincronizada e condicionamento por foto inicial e quadro final `fl2va`).
  - **Botão `⚡ Pré-carregar na GPU`** direto no topo da Aba Vídeo (com alternância em memória sem recarga desnecessária).
  - **Prompt Final de Vídeo 100% Editável**: visualize e edite o prompt positivo e negativo final (com injeção automática de movimentos de câmera e *trigger words* das LoRAs de vídeo ativas).
  - **LoRAs de Vídeo Organizáveis e Editáveis**: suporte a até **3 LoRAs simultâneas**, filtro por **Agrupamento / Grupo** (`Personagem`, `Estilo Visual`, `Movimento / Câmera`, `Aceleração / Turbo`, etc.), catalogação por **Família** e **Modelo Específico**, e edição rápida tanto na Aba Vídeo quanto na Aba Biblioteca.
- **Separação Limpa entre Modelos de Imagem e Vídeo**:
  - **Pony Diffusion V6 XL** definido como modelo padrão nativo de imagem (`Pony` / `SDXL`).
  - Modelos modernos de imagem que estavam misturados em Vídeo (**Krea 2 Turbo**, **Z-Image Turbo**, **FLUX.1 Schnell / Dev**, **FLUX.2 Klein 4B**, **Qwen Image**) agora residem exclusivamente no **Gerador de Imagens** e na **Biblioteca de Imagem**, filtráveis por arquitetura/família.
- **Central de Pré-Download Unificada (`📚 Biblioteca`)**:
  - Pré-baixe em segundo plano **Modelos Base** e **LoRAs** filtrando por **Imagem**, **Vídeo**, **Ambos / Compartilhados** ou **Todos**, com retomada HTTP (`.part`), barra de velocidade e cancelamento instantâneo, sem travar a UI nem alocar VRAM.
  - Remoção completa do antigo *LoRA Browser* — mantendo importação limpa e direta via **URL HTTPS (Civitai `.com`/`.red` ou Hugging Face)** ou **Arquivo `.safetensors`**.
- **Limpeza de Legados**:
  - Removidos: `CogVideoX` (todos), `Wan 2.1`, `LTX Video 0.9.5`, `Juggernaut XL v9`, `RealVisXL v4.0`, `Animagine XL 3.1` e `LoRA Browser`.
  - Abas secundárias (`Referência`, `Composição`, `Sistema`) mantidas visíveis sem timers ou varreduras em segundo plano.

## Estrutura de Arquivos

```text
Dolly_Studio_5.2/
├── Launcher.ipynb               # Entry point 1-clique para Google Colab
├── requirements.txt             # Dependências Python / Diffusers / Gradio 6.x
├── studio_core.py               # StudioEngine (SDXL/Pony + DiT Imagem), downloads, inspeção safetensors
├── studio_pipelines.py          # Pipelines de imagem (txt2img multi-arquitetura, edit, ip-adapter, multi)
├── studio_library.py            # Biblioteca persistente V5.2 (Modelos, LoRAs c/ grupos, Presets, Backup ZIP)
├── studio_presets.py            # Presets fotográficos/estilísticos e tags automáticas por família
├── studio_download.py           # DownloadQueue assíncrona com retomada HTTP p/ SDXL, DiT, Vídeo e LoRAs
├── studio_storage.py            # Escrita atômica JSON/ZIP, validação V5.2 e retrocompatibilidade V3.1–V5.1
├── studio_ui.py                 # UI principal reorganizada + Central de Pré-Download + Biblioteca em sub-abas
├── studio_video_models.py       # Registry V5.2 de modelos nativos de vídeo (Wan 2.2, MiniMax H3, LTX 2.0, Hunyuan)
├── studio_video_core.py         # VideoEngine com suporte a ModularPipeline (MiniMax H3), pré-carga e pré-download
├── studio_video_library.py      # Registro, agrupamento, edição completa e pré-download de LoRAs de vídeo
├── studio_video_pipelines.py    # Geração de vídeo/áudio, Prompt Final editável, triggers de LoRA e A/B
├── studio_video_presets.py      # Perfis de qualidade, movimentos de câmera, negativos e templates de vídeo
├── studio_video_tools.py        # Pós-produção FFmpeg (preserva áudio), Benchmark CSV, Keyframes e Grid MP4
├── studio_video_ui.py           # Aba Vídeo otimizada (Criar Vídeo, Histórico & Sessão, Pós-Produção)
└── studio_wildcards.py          # Sistema de wildcards dinâmicos __categoria/item__
```

## Modelos de Vídeo Suportados (V5.2)

| Modelo | Família | Modalidades | Resolução Base / HD | FPS | Recursos Especiais |
|--------|---------|-------------|---------------------|-----|--------------------|
| ⭐ **Wan 2.2 · TI2V · 5B** | Wan 2.2 | T2V, I2V, TI2V | 832×480 / 1280×704 | 24 | Versátil, pré-carga rápida, até 3 LoRAs |
| ⭐ **MiniMax H3** | MiniMax H3 | T2VA, FL2VA | 960×544 / 1344×768 | 24 | Vídeo + Áudio Estéreo nativo + Foto Inicial/Final |
| ⭐ **Wan 2.2 · T2V · 14B** | Wan 2.2 | T2V | 1280×704 | 24 | Alta definição Texto → Vídeo |
| ⭐ **Wan 2.2 · I2V · 14B** | Wan 2.2 | I2V | 1280×704 | 24 | Alta definição Imagem → Vídeo |
| **LTX Video · 2.0** | LTX Video | T2V, I2V, Keyframe | 768×512 / 1024×576 | 24 | Rápido + Frame inicial/final |
| **HunyuanVideo** | HunyuanVideo | T2V | 1280×720 | 24 | T2V pesado (A100 40/80GB) |

## Modelos de Imagem Nativos (V5.2)

- **Pony / SDXL**: `Pony Diffusion V6 XL` (padrão) + suporte completo a checkpoints customizados (`Pony`, `SDXL 1.0`, `Illustrious`, `NoobAI`).
- **Arquiteturas DiT Separadas para Imagem**: `Krea 2 Turbo`, `Z-Image Turbo`, `FLUX.1 Schnell`, `FLUX.1 Dev`, `FLUX.2 Klein 4B` e `Qwen Image`.
