# Dolly Studio SDXL Pro (v3.1 Modular)

Interface limpa e modular em Gradio + Diffusers para criação e edição de imagens com modelos da família **SDXL** (**SDXL 1.0**, **Illustrious**, **NoobAI** e **Pony**) no Google Colab (GPU L4 / T4).

## Acesso Direto (1 Clique no Google Colab)

```text
https://colab.research.google.com/github/AkiresConnect/Dolly_Studio_SDXL_Pro/blob/main/Launcher.ipynb
```

## Novidades da v3.1

* **Prompts longos (até 600 tokens / 8 blocos CLIP) compatíveis com CPU Offload:** Corrigido o conflito `cpu` vs `cuda:0` que truncava a Caixa 4 quando o modo *Economizar VRAM* estava ligado.
* **Suporte simultâneo a `civitai.com` e `civitai.red`:** Roteamento automático por domínio usando os Secrets `CIVITAI_TOKEN` e `CIVITAI_RED_TOKEN` (ou campos dedicados na Aba 6).
* **Tradutor PT → EN corrigido:** Travado em `source="pt"` para traduzir português mantendo tags em inglês intactas, com aviso visível no Log da interface em caso de falha.
* **Otimização automática L4 / T4:** CPU Offload ativado automaticamente em GPUs ≤16 GB (T4) e desativado na L4 (24 GB); VAE fixado em `float32` na T4 (remove warning `upcast_vae`) e `bfloat16` nativo na L4.
* **Backup em 1 clique (.ZIP):** `gr.DownloadButton` força o download imediato do `dolly_biblioteca_backup.zip`; o importador aceita `.zip` e `.json`.
* **Prompt Final Editável:** Prévia editável de Positivo e Negativo com contador real de tokens/blocos e opção de sobrescrita direta.
* **Compatibilidade LoRA × Checkpoint:** Detecção automática da família do LoRA, semáforo em tempo real na Aba 1, matriz de compatibilidade na Aba 5 e botão para re-classificar LoRAs já salvos.
* **Progresso passo a passo & Log em Tempo Real na UI:** Barra visual com velocidade (`s/it`), tempo restante estimado, parada instantânea no meio dos passos e painel de logs ao vivo na Aba 1.
