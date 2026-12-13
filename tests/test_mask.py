from transformers import AutoTokenizer
from datasets import load_from_disk

MODEL_NAME = "Qwen/Qwen3.5-0.8B"
DATASET_PATH = "data/processed"

print("Carregando tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("\nVerificando chat template...")

template = tokenizer.chat_template

if isinstance(template, dict):
    template = str(template)

print("Possui marcador generation:", "{% generation" in template)
print("Possui marcador endgeneration:", "{% endgeneration" in template)

print("\nCarregando dataset...")
dataset = load_from_disk(DATASET_PATH)

example = dataset["train"][0]

print("\nTestando máscara do assistente...")

result = tokenizer.apply_chat_template(
    example["messages"],
    tokenize=True,
    add_generation_prompt=False,
    return_dict=True,
    return_assistant_tokens_mask=True,
)

print("Chaves retornadas:", result.keys())

if "assistant_masks" in result:
    mask = result["assistant_masks"]

    print("Total de tokens:", len(result["input_ids"]))
    print("Tokens atribuídos ao assistente:", sum(mask))
    print("Tokens fora das respostas do assistente:", len(mask) - sum(mask))
else:
    print("Máscara do assistente não foi retornada.")

print("\nTeste concluído.")
