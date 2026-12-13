
from datasets import load_from_disk
from transformers import AutoTokenizer
from statistics import mean, median

MODEL_NAME = "Qwen/Qwen3.5-0.8B"
DATASET_PATH = "data/processed"

print("Carregando tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Carregando dataset...")
dataset = load_from_disk(DATASET_PATH)

for split_name, split_data in dataset.items():

    lengths = []

    for example in split_data:
        formatted = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )

        tokens = tokenizer(
            formatted,
            add_special_tokens=False,
        )["input_ids"]

        lengths.append(len(tokens))

    ordered = sorted(lengths)

    p90_index = int(len(ordered) * 0.90)
    p95_index = int(len(ordered) * 0.95)

    print("\n" + "=" * 50)
    print(f"DIVISÃO: {split_name.upper()}")
    print("=" * 50)

    print("Exemplos:", len(lengths))
    print("Mínimo:", min(lengths))
    print("Máximo:", max(lengths))
    print("Média:", round(mean(lengths), 2))
    print("Mediana:", median(lengths))
    print("Percentil 90:", ordered[p90_index])
    print("Percentil 95:", ordered[p95_index])

    for limit in [256, 512, 1024]:
        exceeded = sum(length > limit for length in lengths)

        print(
            f"Acima de {limit} tokens: "
            f"{exceeded} ({exceeded / len(lengths) * 100:.1f}%)"
        )

print("\nAnálise concluída.")

