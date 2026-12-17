
from transformers import AutoTokenizer
from datasets import load_from_disk

MODEL_NAME = "Qwen/Qwen3.5-0.8B"
DATASET_PATH = "data/processed"

print("Carregando tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Carregando dataset...")
dataset = load_from_disk(DATASET_PATH)

template = tokenizer.chat_template

old_reasoning = r"""{{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content + '\n</think>\n\n' + content }}"""
new_reasoning = r"""{{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content + '\n</think>\n\n' }}{% generation %}{{- content }}{{- '<|im_end|>' }}{% endgeneration %}{{- '\n' }}"""

old_content = r"""{{- '<|im_start|>' + message.role + '\n' + content }}"""
new_content = r"""{{- '<|im_start|>' + message.role + '\n' }}{% generation %}{{- content }}{{- '<|im_end|>' }}{% endgeneration %}{{- '\n' }}"""

if template.count(old_reasoning) != 1:
    raise RuntimeError("Trecho reasoning não encontrado exatamente uma vez.")

if template.count(old_content) != 1:
    raise RuntimeError("Trecho content não encontrado exatamente uma vez.")

template = template.replace(old_reasoning, new_reasoning)
template = template.replace(old_content, new_content)

tokenizer.chat_template = template

print("\nTemplate adaptado.")

def validate_example(example):
    result = tokenizer.apply_chat_template(
        example["messages"],
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        return_assistant_tokens_mask=True,
    )

    input_ids = result["input_ids"]
    mask = result["assistant_masks"]

    assert len(input_ids) == len(mask)
    assert sum(mask) > 0

    decoded = tokenizer.decode(
        [token for token, selected in zip(input_ids, mask) if selected]
    )

    assert "<|im_end|>" in decoded, (
        "O token de encerramento não foi incluído na máscara."
    )

    return input_ids, mask, decoded


print("\nValidando primeiro exemplo...")
input_ids, mask, decoded = validate_example(dataset["train"][0])

print("Total de tokens:", len(input_ids))
print("Tokens selecionados:", sum(mask))
print("Tokens ignorados:", len(mask) - sum(mask))
print("\nConteúdo selecionado:")
print(decoded)

print("\nValidando todos os conjuntos...")

for split_name, split_data in dataset.items():
    valid = 0

    for example in split_data:
        validate_example(example)
        valid += 1

    print(f"{split_name}: {valid}/{len(split_data)} exemplos válidos")

print("\nTodos os testes passaram.")
