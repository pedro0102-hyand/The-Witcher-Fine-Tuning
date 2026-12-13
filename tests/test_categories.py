from collections import Counter
from datasets import load_dataset

DATASET_NAME = "FelippeTN/witcher3-dataset-ptbr"
dataset = load_dataset(DATASET_NAME)
data = dataset["train"]
categories = Counter(data["category"])

print("=" * 50)
print("DISTRIBUIÇÃO DAS CATEGORIAS")
print("=" * 50)

for category, quantity in categories.most_common():
    percentage = quantity / len(data) * 100

    print(
        f"{category:<25} "
        f"{quantity:>4} exemplos "
        f"({percentage:>5.1f}%)"
    )

print("\nTotal:", sum(categories.values()))
print("Categorias:", len(categories))
