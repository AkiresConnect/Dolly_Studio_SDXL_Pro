# Dolly Studio SDXL Pro 3.6 · Testes de criação

## Executar

Abra o Launcher.ipynb deste repositório no Colab com uma GPU e execute a célula. O launcher busca os módulos na branch indicada. Para testar antes de publicar, use o notebook independente Dolly_Studio_3.6_Colab.ipynb entregue com a versão. Ele já inclui os módulos desta revisão. O link gradio.live funciona enquanto o Colab estiver ativo. Quem receber o link usa a mesma GPU e a mesma biblioteca. Recarregue os cadastros na Aba 5 para ver mudanças de outra sessão.

## Criar na versão 3.6

Digite a descrição no campo Prompt e clique em Gerar imagem. O perfil Prévia usa 16 passos sem um LoRA acelerador. A primeira carga dos modelos internos baixa cerca de 7 GB por modelo. Acompanhe o arquivo atual, MB, velocidade e tempo abaixo da galeria. Uma interrupção preserva a parte recebida para servidores com suporte a Range. A verificação final de SHA-256 se aplica aos pesos dos modelos internos. Os downloads na primeira carga usam o cache da versão 3.5, separado do cache antigo do Hugging Face.

## Baixar sem ocupar a GPU

Em **Biblioteca** (aba 5) ou **Sistema** (aba 6), selecione um ou mais checkpoints e clique em **Baixar em segundo plano**. A fila é compartilhada entre usuários do mesmo servidor e processa um modelo por vez. Volte a Criar e use um modelo disponível enquanto os outros baixam. Para interromper, selecione os nomes e clique em **Cancelar seleção**. Para retomar, selecione novamente e peça o download. O Colab precisa permanecer ativo.

Arquivos diretos usam uma transferência. Nos repositórios SDXL compatíveis com o formato Diffusers, até dois componentes de pesos podem baixar em paralelo. A velocidade em MB/s é a do arquivo indicado. A porcentagem do repositório considera o conjunto de pesos. O SHA-256, quando fornecido pelo repositório, é calculado durante a transferência. A primeira abertura de um arquivo único ainda pode exigir configurações auxiliares.

Use **Pré-carregar na GPU** ao lado do modelo para baixar e preparar a seleção atual enquanto escreve o prompt. Gerar aguarda o fim da carga na fila da GPU. Se mudar a seleção, a próxima geração aplica a nova combinação. Escolher Manual ou Personalizado abre os respectivos ajustes. O prompt principal inicia sem preset fotográfico. Ação, ambiente e tradução ficam em Cena, estilo e tradução. Em Prompt final e negativo, ative a substituição para editar os dois textos manualmente.

Na aba Criar, abra **LoRAs simultâneos · 0/4** logo abaixo do checkpoint. Selecione até quatro LoRAs diferentes, com pesos e triggers independentes. Cada posição funciona sozinha. Escolher Nenhum LoRA limpa apenas aquela posição. A prévia automática inclui os triggers habilitados. O prompt final editado tem precedência. As abas de edição, referência e composição continuam usando apenas o primeiro LoRA.

Em Biblioteca, a matriz ocupa o painel inteiro e tem rolagem própria. Use **Editar LoRA** para selecionar qualquer cadastro e alterar origem, nome, modelo de treino, família, gatilhos e peso padrão. Se escolher uma família específica, a reclassificação automática mantém a correção. Para voltar à identificação automática, escolha Auto, salve e execute a reclassificação.

Para comparar pesos, preencha a primeira posição. Os LoRAs adicionais ficam fixos. Comparar cria três imagens com seed idêntica e pesos 0,4, 0,7 e 1,0. A opção vale para o teste atual e não é salva com o preset.

## Guardar os testes

- Na Aba 1, defina o modelo, LoRA, peso, prompt e qualidade. Abra **Testes salvos**, dê um nome e salve. O mesmo nome atualiza o teste. Carregar repõe a combinação e os parâmetros, inclusive os textos positivo e negativo, a opção de uso do prompt final, passos, sampler, seed, formato e resolução. O perfil de VRAM fica vinculado à máquina atual. Os seletores auxiliares de câmera e ambiente preenchem textos, apenas o texto aplicado entra na configuração.
- Para comparar resultados, clique na imagem e em **Fixar Seed** antes de salvar. Com seed -1 cada execução sorteia um novo lote. Ative o uso do prompt final editado para preservar uma tradução exata. Sem isso o programa recompõe as caixas com as opções e os triggers atuais.
- Em **Parâmetros e seed** da Aba 1, o perfil Manual usa os controles locais. Lightning 4 e 8 usam Euler Trailing, CFG 0 e Face Fix desligado. O negativo não guia esses perfis. Negativo base, reforço de anatomia, tags de família, formato e memória continuam na Aba 6.
- Em português forçado as três primeiras caixas são enviadas ao tradutor e a quarta fica intacta. A contagem é aproximada até carregar o checkpoint. Se um prompt ativo superar 600 tokens reais, a geração pede para reduzir. O modo editado exige positivo preenchido.
- Na Aba 5, é possível editar qualquer LoRA salvo. Os novos cadastros só usam gatilhos declarados ou informados. Confira manualmente os triggers antigos importados.
- Exporte o **ZIP da biblioteca** na Aba 5. Ele contém cadastros, fontes, presets e configurações nomeadas. Não contém imagens nem arquivos de pesos. Para importar, selecione um ZIP ou JSON de biblioteca 3.1 a 3.5 e clique **Mesclar backup com a biblioteca**. Nomes de configurações conflitantes recebem sufixo. Uma cópia anterior é criada antes da mesclagem. Fontes locais precisam continuar acessíveis.

## Google Drive opcional

**MONTAR_GOOGLE_DRIVE** mantém a biblioteca em MyDrive/StudioSDXL_Outputs/studio_library.json. A versão anterior fica em studio_library.previous.json. Ao abrir duas cópias válidas, a mais recente é usada. Imagens e respectivos JSONs ficam no armazenamento temporário do Colab por padrão. A caixa de imagens da Aba 6 é independente.

**PESOS_NO_DRIVE** também monta o Drive e usa MyDrive/StudioSDXL_Outputs/pesos para os três modelos internos e para arquivos Safetensors baixados por link direto. Pode ocupar vários GB por modelo e a leitura pode ser mais lenta. A opção não transfere caches anteriores, caminhos locais ou repositórios carregados via from_pretrained. Se quiser conservar um arquivo desses repositórios, cadastre o link direto do Safetensors compatível. A limpeza de cache da Aba 6 afeta apenas o cache local do Dolly.

## Verificação

Rode `python tests/test_download.py` e `python tests/test_studio.py` com Gradio 6.33.1 e Pillow. Os testes substituem o motor de GPU, usam arquivos temporários e não baixam checkpoints. Para testar no Colab, gere duas imagens com seed 42, salve a configuração, mude o peso do LoRA e repita. Confirme as seeds 42 e 43, o perfil exibido, a persistência do peso após carregar e a leitura do ZIP em uma sessão nova.

Os testes com combinações usam o esquema de biblioteca 3.5. Versões anteriores à 3.5 não leem esse formato. Os cadastros de 3.4 usam o esquema 3.3 e podem ser abertos pela versão nova.
