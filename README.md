# The Witcher 3 — Fine-Tuning de um Modelo de Linguagem

Projeto experimental de adaptação de um Large Language Model (LLM) para responder perguntas sobre o universo de **The Witcher 3**, utilizando um conjunto de dados em português e técnicas de fine-tuning.

## 1. Sobre o projeto

Este projeto surgiu com o objetivo de explorar o processo de especialização de modelos de linguagem para um domínio específico, utilizando como referência o universo de *The Witcher 3: Wild Hunt*.

A proposta consiste em adaptar um modelo de linguagem pré-treinado para melhorar sua capacidade de responder perguntas relacionadas ao jogo, seus personagens, histórias, facções, criaturas, missões, itens e outros elementos do universo.

Além da implementação prática, o projeto explorou diferentes estratégias de treinamento, ferramentas do ecossistema de Machine Learning e os desafios envolvidos na execução local de modelos de linguagem em hardware com recursos limitados.

O desenvolvimento foi realizado em duas etapas principais:

1. Uma primeira abordagem com **LoRA e MLX**.
2. Uma implementação principal com **Full Fine-Tuning em PyTorch**.

## 2. Objetivos

Os principais objetivos do projeto foram:

- Explorar o processo de fine-tuning de modelos de linguagem pré-treinados.
- Adaptar um LLM para um domínio específico utilizando dados relacionados a The Witcher 3.
- Trabalhar com conjuntos de dados estruturados em formato de conversação.
- Investigar diferentes estratégias de adaptação, incluindo LoRA e Full Fine-Tuning.
- Comparar abordagens de treinamento considerando consumo de memória, execução e qualidade das respostas.
- Explorar a utilização da GPU integrada em dispositivos Apple Silicon.
- Avaliar os resultados por meio de métricas de treinamento e testes qualitativos de geração.

## 3. Conjunto de dados

Foi utilizado o dataset público [FelippeTN/witcher3-dataset-ptbr](https://huggingface.co/datasets/FelippeTN/witcher3-dataset-ptbr).

O conjunto contém aproximadamente 547 exemplos relacionados ao universo de The Witcher 3, em português brasileiro.

Os dados são estruturados em mensagens de conversação, contendo informações de identificação, categoria e mensagens associadas aos papéis `system`, `user` e `assistant`. Essa estrutura permite utilizar os exemplos em Supervised Fine-Tuning (SFT), no qual o modelo aprende a produzir respostas a partir de interações previamente construídas.

### 3.1. Divisão dos dados

| Subconjunto | Quantidade | Proporção aproximada |
|---|---:|---:|
| Treinamento | 437 | 80% |
| Validação | 54 | 10% |
| Teste | 56 | 10% |
| **Total** | **547** | **100%** |

Foi utilizada a semente aleatória 42 para garantir a reprodutibilidade da divisão. A distribuição das categorias também foi considerada para que todas estivessem presentes nos três subconjuntos.

Os arquivos JSONL processados ficam em `data/processed/` e possuem os nomes `train.jsonl`, `valid.jsonl` e `test.jsonl`.

### 3.2. Preparação dos dados

Os exemplos foram organizados no formato de conversação esperado pelo modelo e utilizam os papéis `system`, `user` e `assistant`.

Durante a preparação foi identificada uma particularidade no template de conversação do tokenizer: era necessário adaptar os marcadores de geração para delimitar adequadamente os tokens das respostas do assistente.

O template foi adaptado durante o processamento para permitir o uso de máscaras de loss específicas do assistente. Essa configuração faz com que a função de perda seja calculada somente sobre os tokens das respostas do assistente, evitando que o modelo seja treinado para reproduzir também as mensagens de entrada.

### 3.3. Comprimento das sequências

Após a preparação, foram analisados os comprimentos das sequências de treinamento:

- Mínimo: 99 tokens.
- Média: aproximadamente 132 tokens.
- Máximo: 153 tokens.

Com base nessa análise, foi definido um limite de 256 tokens para o treinamento, permitindo acomodar todos os exemplos sem truncamento.

## 4. Primeira abordagem: LoRA com MLX

A primeira implementação utilizou um modelo da família Qwen3 em formato quantizado:

- **Modelo base:** `mlx-community/Qwen3-0.6B-4bit`.
- **Estratégia:** LoRA.
- **Framework:** MLX/MLX-LM.

O identificador exato do modelo utilizado pelos scripts/configurações locais deve ser confirmado antes da reprodução.

### 4.1. Motivação

A escolha inicial foi motivada principalmente pelas limitações de hardware disponíveis.

O equipamento utilizado no desenvolvimento é um Mac mini com chip M4 e 16 GB de memória unificada. Nesse cenário, trabalhar com um modelo menor, quantizado e utilizando uma técnica de fine-tuning eficiente em parâmetros representou uma alternativa interessante.

### 4.2. Como funciona o LoRA?

O LoRA (Low-Rank Adaptation) é uma técnica de Parameter-Efficient Fine-Tuning (PEFT). Em vez de atualizar todos os parâmetros do modelo original, a técnica mantém os pesos principais congelados e adiciona pequenas matrizes treináveis chamadas adaptadores.

Durante o treinamento, somente esses parâmetros adicionais são atualizados.

Entre suas vantagens estão:

- Menor quantidade de parâmetros treináveis.
- Redução do consumo de memória.
- Menor custo computacional em comparação ao treinamento completo.
- Possibilidade de manter o modelo original separado dos adaptadores.

Também foi utilizada uma versão quantizada em 4 bits do modelo, reduzindo ainda mais o espaço necessário para armazenar seus pesos.

### 4.3. Ferramentas utilizadas

- **MLX:** framework de Machine Learning otimizado para Apple Silicon.
- **MLX-LM:** biblioteca para execução e fine-tuning de modelos de linguagem utilizando MLX.
- **LoRA:** estratégia de adaptação eficiente em parâmetros.
- **Qwen3-0.6B:** modelo-base utilizado nessa etapa.

### 4.4. Configuração LoRA

A configuração de [configs/lora_config.py](/Users/pedrojuliosilvasucupira/Desktop/The%20Witcher/configs/lora_config.py) inclui o modelo, o dataset processado, o diretório de adaptadores e parâmetros como rank, learning rate e quantidade de iterações.

Uma configuração YAML gerada para o MLX-LM está disponível em [configs/lora_config.yaml](/Users/pedrojuliosilvasucupira/Desktop/The%20Witcher/configs/lora_config.yaml).

### 4.5. Execução do baseline LoRA

Preparar a configuração e o comando, sem iniciar o treinamento:

```bash
python scripts/train_lora.py
```

Executar o treinamento:

```bash
python scripts/train_lora.py --start
```

O script cria um arquivo de configuração temporário e chama o módulo `mlx_lm.lora`. Os adaptadores são escritos no diretório configurado em `adapters/witcher3-lora/`.

### 4.6. Resultado da primeira abordagem

A implementação permitiu executar o processo de fine-tuning e realizar testes de geração com o modelo adaptado.

Entretanto, os resultados qualitativos apresentaram problemas de repetição, inconsistência e dificuldade na produção de respostas satisfatórias em português.

Embora a estratégia fosse interessante do ponto de vista de eficiência computacional, os resultados obtidos não atenderam às expectativas do projeto. Por esse motivo, foi explorada uma segunda abordagem, modificando o modelo e a estratégia de treinamento.

## 5. Segunda abordagem: Full Fine-Tuning com PyTorch

A segunda implementação utilizou o modelo:

**Qwen/Qwen3.5-0.8B**

Diferentemente da primeira tentativa, foi realizado Full Fine-Tuning, atualizando os parâmetros do próprio modelo durante o treinamento.

Essa etapa representa a implementação principal do projeto.

### 5.1. Motivação da mudança

A mudança teve como objetivo explorar uma arquitetura mais recente da família Qwen e uma estratégia de adaptação mais abrangente.

Também foi utilizada uma implementação baseada em PyTorch, Transformers e TRL para estruturar o novo pipeline.

O Qwen3.5-0.8B permitiu trabalhar com um modelo de aproximadamente 800 milhões de parâmetros, mantendo o experimento dentro de uma escala compatível com os recursos disponíveis.

### 5.2. O que é Full Fine-Tuning?

No Full Fine-Tuning, os parâmetros originais do modelo são atualizados durante o treinamento. Diferentemente do LoRA, não são treinados somente adaptadores adicionais: os pesos do próprio modelo pré-treinado participam do processo de otimização.

Isso permite uma adaptação mais abrangente ao conjunto de dados utilizado. Em contrapartida, aumenta as exigências computacionais, principalmente em relação à memória necessária para armazenar parâmetros, gradientes e estados do otimizador.

### 5.3. Ferramentas utilizadas

- **PyTorch:** operações computacionais do treinamento, incluindo tensores, propagação direta, cálculo de gradientes e atualização dos parâmetros.
- **Hugging Face Transformers:** carregamento do modelo pré-treinado, tokenizer e componentes da arquitetura Qwen3.5.
- **TRL:** fornece o `SFTTrainer`, responsável por estruturar o processo de Supervised Fine-Tuning.
- **MPS (Metal Performance Shaders):** execução de operações computacionais na GPU integrada do Apple Silicon.
- **BF16 (Brain Floating Point 16):** precisão numérica reduzida utilizada para diminuir o consumo de memória.

Apesar do nome, o TRL também oferece ferramentas para treinamento supervisionado e não está restrito a Reinforcement Learning.

### 5.4. Configuração do treinamento

| Parâmetro | Valor |
|---|---|
| Modelo | Qwen/Qwen3.5-0.8B |
| Estratégia | Full Fine-Tuning |
| Épocas | 3 |
| Batch size | 1 |
| Gradient accumulation | 4 |
| Batch efetivo | 4 |
| Learning rate | 0.00001 |
| Otimizador | AdamW |
| Scheduler | Cosine |
| Weight decay | 0.01 |
| Max sequence length | 256 |
| Precisão | BF16 |
| Gradient checkpointing | Ativado |
| Assistant-only loss | Ativado |
| Seed | 42 |

### 5.5. Algumas decisões técnicas

**Gradient accumulation**

Permite acumular gradientes de diferentes lotes antes de atualizar os parâmetros do modelo. Foram usados batch size 1 e gradient accumulation 4, resultando em um batch efetivo de 4 exemplos por atualização.

**Gradient checkpointing**

Reduz o consumo de memória durante o treinamento. Algumas ativações intermediárias não são mantidas e são recalculadas durante a retropropagação.

**AdamW**

Otimizador utilizado para atualizar os parâmetros do modelo com base nos gradientes calculados. Incorpora decaimento dos pesos como estratégia de regularização.

**Cosine scheduler**

Estratégia de ajuste da taxa de aprendizado ao longo do treinamento, seguindo uma curva cosseno.

## 6. Resultados do treinamento

O treinamento da segunda abordagem foi concluído com sucesso.

| Métrica | Resultado |
|---|---:|
| Épocas | 3 |
| Steps de treinamento | 330 |
| Tempo total | 1.090 segundos |
| Training loss final | 2.3458 |
| Evaluation loss final | 2.6161 |
| Evaluation mean token accuracy | 50,47% |

### 6.1. Evolução da perda na validação

| Época | Evaluation loss |
|---|---:|
| 1 | 2.633 |
| 2 | 2.604 |
| 3 | 2.616 |

Foi observada uma redução da perda entre a primeira e a segunda época, seguida de uma pequena elevação na terceira. Esse comportamento pode indicar o início de uma tendência de sobreajuste, mas não é suficiente, isoladamente, para confirmar overfitting.

### 6.2. Interpretação dos resultados

A redução da training loss indica que o modelo conseguiu ajustar seus parâmetros aos exemplos utilizados durante o treinamento.

A evaluation loss permite observar o comportamento do modelo diante de exemplos que não participaram diretamente da atualização dos pesos.

A mean token accuracy representa a proporção de tokens previstos corretamente segundo o critério de avaliação utilizado.

Essas métricas ajudam a acompanhar o processo de treinamento, mas não garantem, por si só, que as respostas produzidas sejam factualmente corretas ou coerentes. Por isso, também foram realizados testes qualitativos de geração.

## 7. Testes de geração

Após o treinamento, foi desenvolvido um script de inferência para carregar o modelo ajustado e realizar perguntas sobre o universo de The Witcher 3.

A inferência utiliza o modelo salvo em `outputs/qwen3.5-witcher-full/`, o tokenizer e a estrutura de mensagens de conversação.

Foram utilizadas perguntas sobre personagens e relações importantes da história. Os testes demonstraram que o modelo conseguia produzir respostas relacionadas ao assunto solicitado, mas também apresentava erros factuais relevantes.

Entre os problemas observados estavam:

- Classificação incorreta de Geralt como humano ou elfo, em vez de witcher.
- Identificação incorreta de Yennefer como feiticeira de sangue.
- Descrição incorreta da natureza de Ciri e de sua relação com os demais personagens.

Esses resultados demonstram que a adaptação não garantiu a aquisição de conhecimento factual confiável sobre o domínio.

A capacidade de produzir respostas com aparência coerente não deve ser confundida com a capacidade de fornecer informações corretas.

## 8. Limitações do projeto

### 8.1. Tamanho do dataset

O conjunto utilizado possui aproximadamente 547 exemplos, uma quantidade relativamente pequena para adaptar um modelo de linguagem com centenas de milhões de parâmetros.

### 8.2. Distribuição das categorias

Embora todas as categorias estejam presentes nos subconjuntos de treinamento, validação e teste, algumas possuem poucos exemplos. Isso pode dificultar a aprendizagem de informações específicas e reduzir a capacidade de generalização para determinados assuntos.

### 8.3. Capacidade do modelo

O Qwen3.5-0.8B possui aproximadamente 800 milhões de parâmetros. Apesar de adequado para experimentos locais, sua capacidade é limitada quando comparado a modelos maiores.

### 8.4. Qualidade das respostas

Os testes qualitativos identificaram erros factuais sobre personagens e elementos importantes do universo de The Witcher 3. Portanto, o modelo ainda não pode ser considerado uma fonte confiável de informações sobre o jogo.

### 8.5. Avaliação incompleta

A avaliação realizada foi inicial e não contempla uma análise abrangente de todos os aspectos da geração.

O subconjunto de teste, composto por 56 exemplos, foi reservado e não foi utilizado no treinamento ou na avaliação final registrada. Também não foi realizada uma comparação experimental controlada entre o modelo original e o modelo ajustado, nem entre LoRA e Full Fine-Tuning mantendo todas as demais variáveis constantes.

Consequentemente, não é possível atribuir todas as diferenças observadas exclusivamente às técnicas de fine-tuning utilizadas.

### 8.6. Restrições de hardware

O treinamento completo foi realizado localmente em um Mac mini M4 com 16 GB de memória unificada.

Para viabilizar a execução, foram necessárias estratégias de economia de memória, como BF16, Gradient Accumulation e Gradient Checkpointing. Além disso, algumas operações da arquitetura do modelo não possuíam kernels especializados disponíveis para MPS no ambiente utilizado, exigindo implementações de referência em PyTorch e podendo reduzir o desempenho.

## 9. Instalação e ambientes

O projeto possui rotas de execução diferentes e pode exigir ambientes separados.

Dependências combinadas estão listadas em `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

Em Apple Silicon, a execução PyTorch/Transformers/TRL deve ser preparada em um ambiente compatível com MPS. A instalação exata pode variar conforme a versão do macOS, do PyTorch e do Python.

O projeto também possui ambientes locais como `.venv/` e `.venv-full/`, que não são versionados e não devem ser considerados parte da distribuição do código.

## 10. Estrutura do projeto

```text
The Witcher/
├── configs/
│   ├── lora_config.py
│   └── lora_config.yaml
├── data/
│   └── processed/
├── scripts/
│   ├── analyze_dataset.py
│   ├── download_dataset.py
│   ├── download_model.py
│   ├── prepare_dataset.py
│   ├── split_dataset.py
│   ├── train_lora.py
│   ├── train_full.py
│   └── text_inference.py
├── tests/
├── adapters/
├── models/
├── outputs/
├── results/
├── logs/
├── requirements.txt
└── README.md
```

Modelos, adaptadores, checkpoints e demais arquivos de grande porte podem ser armazenados localmente, sem necessariamente fazer parte do versionamento do Git.

## 11. Execução da versão Full Fine-Tuning

Os caminhos e parâmetros do treino full estão definidos em [scripts/train_full.py](/Users/pedrojuliosilvasucupira/Desktop/The%20Witcher/scripts/train_full.py).

```bash
python scripts/train_full.py
```

Por padrão, o script espera o dataset processado em `data/processed/` e grava os resultados em `outputs/qwen3.5-witcher-full/`.

Após o treinamento:

```bash
python scripts/text_inference.py
```

O script de inferência utiliza por padrão o modelo ajustado salvo em `outputs/qwen3.5-witcher-full/`.

## 12. Tecnologias utilizadas

| Tecnologia | Aplicação |
|---|---|
| Python | Linguagem principal |
| PyTorch | Computação e treinamento |
| Hugging Face Transformers | Modelos e tokenizers |
| Hugging Face TRL | Supervised Fine-Tuning |
| Hugging Face Datasets | Preparação e manipulação dos dados |
| MLX / MLX-LM | Primeira abordagem experimental |
| LoRA | Fine-tuning eficiente em parâmetros |
| MPS | Aceleração em Apple Silicon |
| BF16 | Precisão numérica reduzida |
| AdamW | Otimização dos parâmetros |
| Git / GitHub | Versionamento e documentação |

## 13. Considerações finais

O desenvolvimento deste projeto permitiu explorar diferentes estratégias de adaptação de modelos de linguagem, desde técnicas eficientes em parâmetros até o treinamento completo dos pesos de um modelo pré-treinado.

A primeira abordagem, baseada em Qwen3-0.6B, MLX e LoRA, demonstrou a viabilidade de realizar experimentos de fine-tuning com baixo consumo de recursos.

A segunda abordagem, baseada em Qwen3.5-0.8B, PyTorch e Full Fine-Tuning, permitiu desenvolver e concluir um pipeline de treinamento mais abrangente, explorando técnicas de otimização e gerenciamento de memória.

Apesar da conclusão técnica do treinamento, os testes demonstraram que a redução da função de perda não garante, necessariamente, respostas factualmente corretas.

O projeto evidencia a importância da qualidade e diversidade dos dados, da escolha do modelo, das estratégias de treinamento e, principalmente, de uma avaliação criteriosa dos resultados.

Mais do que produzir um modelo especializado, o trabalho permitiu compreender, na prática, os desafios envolvidos na adaptação de LLMs para domínios específicos e as diferenças entre executar um treinamento com sucesso e obter um modelo realmente confiável.

**Status:** treinamento principal concluído. Avaliação qualitativa inicial realizada. Limitações documentadas.
