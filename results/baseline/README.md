
# Baseline - Qwen3-0.6B-4bit

## Configuração
- Modelo: mlx-community/Qwen3-0.6B-4bit
- Framework: MLX-LM
- Quantização: 4-bit
- Hardware: Mac Mini M4 (16 GB)
- Fine-tuning: Nenhum

## Experimento 1

Pergunta:
Quem é Geralt de Rivia?

Observações:
- Identificou parcialmente o personagem.
- Apresentou informações imprecisas.
- Exibiu bloco <think>.
- Atingiu o limite de 256 tokens.
- Resposta incompleta.

## Experimento 2

Pergunta:
Quem é Geralt de Rivia?

Observações:
- Não exibiu bloco <think>.
- Apresentou repetição excessiva.
- Construção textual incoerente.
- Não forneceu informações relevantes suficientes.
- Gerou 82 tokens.

## Conclusão preliminar

O modelo-base apresentou dificuldades de precisão factual,
coerência textual e geração de respostas informativas
sobre o universo de The Witcher 3.

Esses resultados serão utilizados como referência
qualitativa para a avaliação após o fine-tuning.
