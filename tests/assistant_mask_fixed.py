from transformers import AutoTokenizer
from datasets import load_from_disk

MODEL_NAME = "Qwen/Qwen3.5-0.8B"
DATASET_PATH = "data/processed"

print("Carregando tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Carregando dataset...")
dataset = load_from_disk(DATASET_PATH)

# Criamos uma cópia do template para preservar o original.
template = tokenizer.chat_template

# Delimita somente o conteúdo da resposta do assistente.
old_reasoning = r"""{{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content + '\n</think>\n\n' + content }}"""

new_reasoning = r"""{{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content + '\n</think>\n\n' }}{% generation %}{{- content }}{% endgeneration %}"""

old_content = r"""{{- '<|im_start|>' + message.role + '\n' + content }}"""

new_content = r"""{{- '<|im_start|>' + message.role + '\n' }}{% generation %}{{- content }}{% endgeneration %}"""

if template.count(old_reasoning) != 1:
    raise RuntimeError("Não foi possível localizar o trecho de reasoning esperado.")

if template.count(old_content) != 1:
    raise RuntimeError("Não foi possível localizar o trecho de conteúdo esperado.")

template = template.replace(old_reasoning, new_reasoning)
template = template.replace(old_content, new_content)

tokenizer.chat_template = template

print("\nTemplate adaptado em memória.")

# Testamos um exemplo de treinamento.
example = dataset["train"][0]

result = tokenizer.apply_chat_template(
    example["messages"],
    tokenize=True,
    add_generation_prompt=False,
    return_dict=True,
    return_assistant_tokens_mask=True,
)

input_ids = result["input_ids"]
mask = result["assistant_masks"]

print("\n" + "=" * 50)
print("RESULTADO DA MÁSCARA")
print("=" * 50)

print("Total de tokens:", len(input_ids))
print("Tokens da resposta:", sum(mask))
print("Tokens ignorados na loss:", len(mask) - sum(mask))

print("\nConteúdo identificado como resposta:")
assistant_tokens = [
    token_id
    for token_id, is_assistant in zip(input_ids, mask)
    if is_assistant
]

print(tokenizer.decode(assistant_tokens))

# Verificações básicas.
assert len(input_ids) == len(mask)
assert sum(mask) > 0

print("\nMáscara gerada com sucesso.")

# Verificamos se todos os exemplos possuem tokens de resposta.
print("\nValidando os três conjuntos...")

for split_name, split_data in dataset.items():
    valid_examples = 0

    for item in split_data:
        encoded = tokenizer.apply_chat_template(
            item["messages"],
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_assistant_tokens_mask=True,
        )

        assert len(encoded["input_ids"]) == len(encoded["assistant_masks"])

        if sum(encoded["assistant_masks"]) > 0:
            valid_examples += 1

    print(
        f"{split_name}: "
        f"{valid_examples}/{len(split_data)} exemplos válidos"
    )

    assert valid_examples == len(split_data)

print("\nTodos os testes passaram.")
