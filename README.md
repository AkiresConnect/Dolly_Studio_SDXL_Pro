# Studio SDXL Modular

Interface modular em Gradio + Diffusers para geração e edição de imagens com modelos da família **SDXL** (**SDXL 1.0**, **Illustrious**, **NoobAI** e **Pony**) no Google Colab (GPU L4 / T4), com carregamento sob demanda (*lazy loading*).

## Acesso Rápido (1 Clique no Google Colab)

Depois de substituir `SEU_USUARIO/studio-sdxl-modular` pelo seu usuário e repositório no `Launcher.ipynb`, use este link direto em qualquer PC ou para compartilhar:

```text
https://colab.research.google.com/github/SEU_USUARIO/studio-sdxl-modular/blob/main/Launcher.ipynb
```

## Estrutura do Repositório

```text
studio-sdxl-modular/
├── Launcher.ipynb       # Notebook de 1 célula para abrir no Google Colab
├── studio_core.py       # GPU, VRAM, downloads autenticados (curl), LoRAs, IP-Adapter e prompts longos
├── studio_pipelines.py  # Pipelines Txt2Img, Inpaint/Img2Img, IP-Adapter, Multi-Sujeito e Face Fix
├── studio_ui.py         # Interface Gradio em 5 abas
├── requirements.txt     # Dependências Python
├── .gitignore           # Impede envio acidental de chaves, logs e arquivos .safetensors
└── README.md            # Documentação
```

## Segurança da API Key do Civitai

Nunca salve sua chave do Civitai no código-fonte. Use uma das duas opções seguras:

1. **Colab Secrets (recomendado para uso próprio):** Clique no ícone de **Chave (Secrets)** na barra lateral esquerda do Colab, crie `CIVITAI_TOKEN` com a sua chave e ative o acesso para o notebook.
2. **Aba 5 da interface (ideal para convidados):** Cole a chave no campo de senha da Aba 5 — ela fica apenas na memória RAM da sessão ativa.

## Recursos das 5 Abas

1. **Gerar (Texto → Imagem):** Perfis de velocidade (incluindo SDXL-Lightning 4 e 8 passos), prompts longos sem corte de 77 tokens, lotes em tempo real com botão Parar, Face Fix nativo e exportação `.zip` + `.json`.
2. **Editar Imagem & Inpaint:** Pincel para edição localizada preservando 100% fora da máscara e modo Img2Img.
3. **Referência Visual & Troca de Rosto:** IP-Adapter Plus-Face e Plus (ViT-H) baixados sob demanda.
4. **Compositor Multi-Sujeito:** Separa dois sujeitos por zonas com máscara suave para evitar vazamento de atributos.
5. **Modelos, LoRAs & Sistema:** Telemetria de VRAM, limpeza de memória, LoRAs customizados, token de sessão e integração opcional com Google Drive.
