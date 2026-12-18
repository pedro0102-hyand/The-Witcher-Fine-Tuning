# The Witcher 3 – Fine-Tuning de LLM

Projeto de adaptação de um modelo de linguagem para responder perguntas sobre o universo de *The Witcher 3: Wild Hunt*, utilizando Full Fine-Tuning com PyTorch e Transformers.

## Objetivo

Adaptar um modelo de linguagem pré-treinado para melhorar sua capacidade de responder perguntas relacionadas a personagens, história, lore, facções, bestiário, missões, itens e mecânicas de The Witcher 3.

## Modelo utilizado

- **Modelo-base:** [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- **Método:** Full Fine-Tuning.
- **Frameworks:** PyTorch, Hugging Face Transformers e TRL.
- **Precisão numérica:** BF16.
- **Dispositivo de treinamento:** Apple Silicon MPS.

Foi realizado o ajuste dos pesos do modelo completo, sem utilização de LoRA ou outros métodos de adaptação parcial.

## Dataset

Foi utilizado o dataset [FelippeTN/witcher3-dataset-ptbr](https://huggingface.co/datasets/FelippeTN/witcher3-dataset-ptbr), contendo exemplos de conversas em português relacionados ao universo do jogo.

O conjunto original possui aproximadamente 547 exemplos, organizados em mensagens com papéis `system`, `user` e `assistant`, além de identificadores e categorias.

### Divisão dos dados

| Conjunto | Exemplos |
|---|---:|
| Treinamento | 437 |
| Validação | 54 |
| Teste | 56 |
| **Total** | **547** |

A divisão foi realizada com seed 42, preservando a presença das categorias nos diferentes conjuntos.

## Configuração do treinamento

| Parâmetro | Configuração |
|---|---|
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

O treinamento foi realizado utilizando o conjunto de treinamento, com avaliação ao final de cada época e salvamento de checkpoints.

## Resultados

O treinamento foi concluído com sucesso, executando 330 passos em aproximadamente 18 minutos.

| Métrica | Resultado |
|---|---:|
| Loss média de treinamento | 2.3458 |
| Loss de validação final | 2.6161 |
| Mean token accuracy na validação | 50,47% |
| Tempo de treinamento | 1090 segundos |

### Evolução da validação

| Época | Eval Loss |
|---|---:|
| 1 | 2.633 |
| 2 | 2.604 |
| 3 | 2.616 |

Os resultados demonstraram redução consistente da loss de treinamento. Entretanto, a loss de validação apresentou melhora até a segunda época, seguida de uma pequena elevação na terceira, indicando possível início de sobreajuste.

## Avaliação qualitativa

Foram realizados testes iniciais de geração de texto utilizando perguntas sobre personagens e relações narrativas do jogo.

Embora o modelo tenha conseguido produzir respostas coerentes em termos de estrutura textual, foram identificadas inconsistências factuais, incluindo informações incorretas sobre Geralt, Yennefer e Ciri.

Esses resultados demonstram que a redução da loss não garante, necessariamente, precisão factual ou compreensão adequada do domínio.

## Limitações

- Dataset relativamente pequeno, com 547 exemplos.
- Possível presença de inconsistências factuais nos dados utilizados.
- Categorias com poucos exemplos, limitando a diversidade de aprendizado.
- Capacidade limitada do modelo-base, que possui 0,8 bilhão de parâmetros.
- Identificação de erros factuais e associações semânticas incorretas durante a geração.
- Indícios de possível sobreajuste nas últimas épocas.
- Avaliação qualitativa inicial limitada, sem uma comparação sistemática completa com o modelo original.
- Não foi realizada ainda uma avaliação quantitativa abrangente utilizando o conjunto de teste reservado.

## Estrutura do projeto

```text
The Witcher/
├── data/
│   └── processed/
├── scripts/
│   ├── train_full.py
│   └── text_inference.py
├── tests/
├── logs/
├── outputs/
│   └── qwen3.5-witcher-full/
└── README.md
```

## Execução

Ative o ambiente virtual:

```bash
source .venv-full/bin/activate
```

Para executar o treinamento:

```bash
python scripts/train_full.py
```

Para testar a geração de texto:

```bash
python scripts/text_inference.py
```

O modelo ajustado está disponível localmente em:

```text
outputs/qwen3.5-witcher-full
```

## Considerações finais

O projeto demonstrou a viabilidade técnica de realizar Full Fine-Tuning de um modelo Qwen3.5-0.8B em hardware Apple Silicon, utilizando PyTorch e MPS.

Apesar da conclusão bem-sucedida do treinamento, os testes iniciais evidenciaram limitações relacionadas à precisão factual e à consistência das respostas. Portanto, os resultados devem ser interpretados como uma primeira etapa experimental de adaptação de um modelo de linguagem a um domínio específico.