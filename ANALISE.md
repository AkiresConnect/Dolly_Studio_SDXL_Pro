# Dolly Studio 4.0 · Revisão da integração

## Decisão

Aprovação parcial para uma versão de testes. A base é o ZIP SDXL 3.6 com o Video Studio 1.2, que já corrigia a câmera e incluía a comparação com e sem LoRA. O código anterior e os notebooks independentes continuam disponíveis. Nenhuma publicação no GitHub foi feita.

## Evidência local

| Execução anterior com Wan 5B | GPU | Tempo de geração | Pico de VRAM alocada |
|---|---|---:|---:|
| Texto, 832 × 480, 121 quadros, 30 passos | A100 40 GB | 88,30 s | 25,15 GiB |
| Retrato HD 1280 × 704, 121 quadros | A100 80 GB | 296,45 s | 28,40 GiB |
| Gato 608 × 608, 241 quadros, sem adaptador | A100 80 GB | 180,46 s | 27,25 GiB |
| Mesmo gato e parâmetros com Turbo 0,75 | A100 80 GB | 195,15 s | 27,98 GiB |

Os tempos vieram dos CSVs anteriores do usuário. Não são medições da v4. A primeira carga do Wan incluiu cerca de 31 GB de transferência e mais de três minutos de preparo. O Turbo não acelerou o teste com 30 passos e CFG 5. Isso não estabelece o resultado em outras configurações. A meta de 60 segundos e o limite de 16 GB da proposta não foram demonstrados.

## O que foi aceito e adaptado

| Tema | Implementação e motivo |
|---|---|
| Ciclo de vida | BaseEngine coordena os dois motores. Uma fila serializa usos da GPU. O programa descarrega o motor oposto ao solicitar carga, preservando a navegação e os downloads. Ações de abrir abas não expulsam o modelo de outro usuário. |
| Memória | Apenas um pipeline de geração residente. O cache de pesos fica em disco. Manter dois modelos completos em RAM aumenta o risco de encerrar o Colab. Wan 5B usa a GPU diretamente a partir de 32 GiB. Nos demais casos o Diffusers alterna componentes entre CPU e GPU. A14B e Hunyuan ficam bloqueados em GPUs abaixo de 32 GiB como precaução desta versão. |
| Catálogo | O registro de modelos mapeia cada combinação de família e entrada à classe e ao repositório correspondentes. O backup unificado guarda adaptadores de vídeo em uma coleção separada para impedir que apareçam no SDXL. IDs SHA-256 identificam os arquivos. A verificação das chaves do arquivo elimina alguns erros, mas não identifica com certeza a família. A modalidade e o motor informados no cadastro também participam da validação. |
| Criação | Texto ou foto, tradução manual, câmera por texto, prévia do enquadramento, duração, seed, CFG, perfis, dois LoRAs, A/B, pré-carga, cancelamento por sessão e estimativa de tempo por passo. Comparações reutilizam a seed. |
| Intercâmbio | Galeria para vídeo, quadro percentual para edição, edição para vídeo. O campo media_type distingue os JSONs, preservando os campos de configuração específicos. JSONs antigos de vídeo usam Wan 5B por padrão. O editor abre uma imagem, sem tentar converter parâmetros de vídeo em parâmetros SDXL. |
| Persistência | Histórico, CSV e ZIP da geração. Opções de Drive independentes. O CSV inclui toda a sessão e o ZIP de vídeo só inclui os MP4 e JSON da geração atual. Os nomes de arquivos e prompts podem ser vistos por outras pessoas com o link. |
| Ferramentas | Benchmark optativo sobre motores e perfis selecionados, com CSV parcial se houver falha. A exportação é independente da geração e usa FFmpeg na CPU. Lanczos 2×/4× e interpolação por movimento são técnicas clássicas. Não adicionam detalhes aprendidos e podem introduzir artefatos. |

## Compatibilidade e fontes técnicas

- [Wan 5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) aceita texto e imagem. [Wan A14B texto](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers) e [Wan A14B imagem](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers) têm conjuntos de pesos distintos. A14B pode exigir muito mais disco e RAM.
- CogVideoX 2B fica em texto. O 5B usa um [checkpoint próprio para imagem](https://huggingface.co/zai-org/CogVideoX-5b-I2V). Na integração, os dois usam 720 × 480 e 49 quadros a 8 fps. O perfil define os passos.
- [LTX 0.9.5](https://huggingface.co/Lightricks/LTX-Video-0.9.5) usa condicionamento com quadro inicial e final opcionais. A opção de último quadro fica restrita a esse pipeline. [HunyuanVideo](https://huggingface.co/hunyuanvideo-community/HunyuanVideo) fica em texto.
- A implementação usa as classes já instaladas de Diffusers 0.43.0. As assinaturas foram verificadas localmente. Os modelos extras são experimentais. Faltam medições com pesos integrais, inclusive limites por GPU, acesso aos repositórios, LoRAs e primeira carga.

## O que não foi aprovado para ativação automática

- Instalar forks Git, xFormers, FlashAttention, bitsandbytes e compilação forçada no ambiente SDXL. Dependem de CUDA, Torch, camadas e versões específicas. Compilar em cada mudança de formato pode aumentar o tempo inicial. Quantização e compilação precisam de testes separados com e sem LoRA.
- Inferir compatibilidade por uma chave genérica ou baixar LoRAs sem verificar. Foram incluídos cadastro por arquivo e por link direto, sem catálogo remoto pesquisável nem pacote pré-instalado.
- RIFE, Real-ESRGAN, troca de prompt por intervalo e cache duplo em RAM ficaram fora desta versão. Um callback por passo de remoção de ruído não seleciona o intervalo temporal dos quadros.
- A aba de vídeo carrega modelos pelo Hub sob demanda. A fila de downloads de checkpoints de imagem permanece independente. Não há pré-download em segundo plano de repositórios de vídeo completos.

## Validação

12 testes do núcleo, 6 de transferência e 6 de integração. Os testes de integração usam contratos reais das classes e saída simulada para verificar tipos, controle da GPU, adaptação, backup, benchmark, exportação e restauração. O teste de CPU do Wan usa pesos aleatórios, embeddings fixos e dois passos, com codificação e decodificação de cinco quadros por modo. Ele não mede qualidade.

O teste SDXL reduzido gerou 11 imagens e alternou quatro adaptadores. O teste de navegador no Edge passou pela geração SDXL, envio ao vídeo, MP4 simulado e extração para o editor. O envio da edição foi testado como função. O FFmpeg foi testado com ampliação 2× e saída a 60 fps. Não houve acesso a uma GPU do Colab, execução com pesos grandes, publicação ou validação de Drive e de link público nesta revisão.
