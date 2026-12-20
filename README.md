# Dolly Studio 5.3

## Iniciar no Colab

1. Extraia o pacote e abra `Launcher.ipynb` no Colab. Guarde o ZIP original para o envio.
2. Selecione uma GPU e execute a célula. Quando o Colab solicitar o arquivo, envie `Dolly_Studio_5.3.zip`. O launcher utiliza o pacote enviado e dispensa a publicação no GitHub.
3. Para reaproveitar pesos entre sessões, habilite `PESOS_NO_DRIVE` antes de executar. Se o modelo exigir acesso, configure as credenciais nos Secrets do Colab. Quem tiver o link público poderá acessar a interface.
4. Antes de importar uma biblioteca antiga, exporte uma cópia em **Biblioteca → Catálogo e backup**. O backup guarda os cadastros. Preserve também os arquivos de pesos.

## Primeiro teste da 5.3

Em **Vídeo**, comece com **Wan 2.2 TI2V 5B**, perfil **Prévia**, sem LoRA. O campo de cena já vem preenchido em inglês. Clique em **Verificar recursos** e depois em **Gerar vídeo**. O teste mede a disponibilidade do momento e estima a memória adicional. Os valores variam com os pesos, a duração, o formato e as LoRAs.

- **Pré-carregar** prepara o modelo antes da geração. No MiniMax H3 o codificador de texto é transferido por camada e o transformer por blocos. O processo pode ficar mais lento. O perfil mínimo do H3 usa 124 quadros, cerca de cinco segundos.
- **Reduzir qualidade e repetir se faltar memória** vem ativado. Com pouca margem o estúdio pode usar uma prévia menor desde o início. Em caso de erro de memória recuperável, tenta novamente uma vez com a mesma seed e o mesmo modelo. Não troca de família. Se o Colab encerrar o processo por falta de RAM, a sessão precisa ser reiniciada.
- **Parar** interrompe a pré-carga ou a geração da sessão nos pontos de controle. Uma leitura de rede, carga de componente, operação CUDA ou exportação de áudio já iniciada pode precisar terminar. Em **Biblioteca** use **Cancelar seleção** ou **Parar toda a fila**. Downloads gerenciados de modelos preservam partes para retomada quando o servidor permite.
- **Criar → Verificar acesso** testa o modelo de imagem. Para [Krea 2 Turbo](https://huggingface.co/krea/Krea-2-Turbo), solicite acesso com sua conta e use um token de leitura autorizado para esse modelo. Configure HF_TOKEN nos Secrets e permita acesso ao notebook ou abra **Sistema → Hugging Face**. A chave em memória é compartilhada pela sessão. Mantenha o link do Gradio privado.
- Se a verificação de espaço acusar disco insuficiente, use um armazenamento com mais capacidade. O cálculo de prévia pode incluir arquivos do cache antigo. No download, a aplicação tenta reutilizá-los quando a revisão, o tamanho e o sistema de arquivos permitem.

## Preparar modelos e LoRAs

**Biblioteca → Downloads** permite selecionar vários itens para baixar em disco. O botão de baixar todos inclui todos os pendentes do filtro, o que pode consumir bastante espaço. Para cancelar, marque os itens e clique em **Cancelar**.

**Imagem** reúne Pony Diffusion V6 XL, Krea 2, FLUX, Qwen Image e Z-Image. O cadastro de modelos fica no painel recolhível. Para LoRAs, use um link ou envie um arquivo safetensors.

**LoRAs de vídeo** permite cadastrar, editar e pré-baixar. Selecione a família e, para pesos específicos, a variante exata. Em Wan 2.2, diferencie 5B de 14B e texto de imagem. Use grupos para localizar movimentos, estilos ou personagens. Desmarque a validação imediata para cadastrar uma URL sem baixar os pesos.

**Compartilhados** mostra os cadastros marcados para os dois tipos de download. A marcação organiza o catálogo e não converte pesos entre arquiteturas. A geração continua usando a família e a modalidade do cadastro.

## Criar um vídeo

1. Selecione Wan 2.2 ou MiniMax H3. Para animar uma foto, envie a imagem antes de clicar em **Pré-carregar**. O motor pode distribuir componentes entre RAM e GPU.
2. Descreva a cena e escolha o movimento de câmera. Combine até três LoRAs compatíveis. A primeira posição oferece edição rápida.
3. Em **Prompt final e negativo**, monte a prévia e edite o texto. Desmarque a opção de usar o texto editado para voltar à composição automática. MiniMax H3 ignora o prompt negativo.
4. Em **Histórico**, restaure o JSON para recuperar os parâmetros. Reenvie os quadros e selecione novamente as LoRAs necessárias.

## Outras abas

**Referência** usa SDXL ou Pony. Abra o painel de foto de destino se quiser pintar a área a alterar. **Composição** reúne os dois sujeitos lado a lado. **Sistema** agrupa renderização, memória, credenciais e modelos de referência.

## Testes locais

Instale PyTorch e torchvision compatíveis com o ambiente e as dependências de `requirements.txt`. Execute cada suíte em um processo separado, pois os testes de imagem substituem módulos por simuladores.

```sh
python tests/test_download.py
python tests/test_studio.py
python tests/test_video.py
python tests/wan_cpu.py
```

Os testes locais usam geração simulada e arquivos pequenos. O pacote não inclui modelos, LoRAs ou credenciais.
