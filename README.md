# Dolly Studio SDXL Pro (v3 Modular)

Interface limpa e modular em Gradio + Diffusers para criação e edição de imagens com modelos da família **SDXL** (**SDXL 1.0**, **Illustrious**, **NoobAI** e **Pony**) no Google Colab (GPU L4 / T4).

## Acesso Direto (1 Clique no Google Colab)

```text
https://colab.research.google.com/github/AkiresConnect/Dolly_Studio_SDXL_Pro/blob/main/Launcher.ipynb
```

## Novidades da v3

* **Aba 1 (Criar) limpa e estruturada:** 4 caixas de prompt independentes (**Personagem/Sujeito**, **Ação/Cena**, **Cenário/Ambiente** e **Prompts Positivos/Técnicos**) com botões **Gerar/Parar** ao lado, tradução automática opcional **PT → EN** e assistente de presets.
* **Aba 5 (Biblioteca):** Salve Checkpoints, LoRAs (com detecção automática de arquitetura e extração de *trigger words*) e Presets de Prompt Positivo para alternar com 1 clique. Inclui **Exportar / Importar `.json`** para manter seu catálogo entre sessões.
* **Motor blindado (`studio_core.py`):**
  * Fallback automático de `CLIPTextModel` / `VAE` para checkpoints *pruned/UNet-only* do Civitai (resolve `SingleFileComponentError`).
  * Multi-Adapter real: permite usar **SDXL-Lightning (4p/8p)** simultaneamente com **LoRAs customizados**, com telemetria real de camadas PEFT injetadas.
* **Aba 6 (Ajustes Avançados & Sistema):** Controles técnicos isolados, telemetria de VRAM + Disco, limpeza de cache e autenticação segura do Civitai.

## Estrutura dos Arquivos

```text
Dolly_Studio_SDXL_Pro/
├── Launcher.ipynb       # Inicializador de 1 célula para Google Colab
├── studio_core.py       # GPU, VRAM, curl Civitai, inspeção safetensors, fallback CLIP e multi-adapter
├── studio_presets.py    # Presets modulares e compositor estruturado de prompt
├── studio_library.py    # Catálogo persistente de Checkpoints, LoRAs e Presets + Backup JSON
├── studio_pipelines.py  # Pipelines Txt2Img, Inpaint/Img2Img, IP-Adapter, Multi-Sujeito e Face Fix
├── studio_ui.py         # Interface Gradio em 6 abas
├── requirements.txt     # Dependências Python
├── .gitignore           # Protege contra envio de chaves, modelos pesados e logs
└── README.md            # Documentação
```
