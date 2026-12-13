import random
from collections import defaultdict, Counter
from datasets import load_dataset, DatasetDict
from pathlib import Path

DATASET_NAME = "FelippeTN/witcher3-dataset-ptbr"
SEED = 42
TRAIN_SIZE = 437
VALIDATION_SIZE = 54
TEST_SIZE = 56

print("Carregando dataset...")
dataset = load_dataset(DATASET_NAME)["train"]

# Agrupa os exemplos por categoria.
groups = defaultdict(list)

for example in dataset:
    groups[example["category"]].append(example)
rng = random.Random(SEED)

validation_examples = []
test_examples = []
remaining_examples = []

print("\nReservando exemplos por categoria...")

for category, examples in groups.items():
    examples = list(examples)
    rng.shuffle(examples)

    # Um exemplo para validação e outro para teste.
    validation_examples.append(examples.pop())
    test_examples.append(examples.pop())
    remaining_examples.extend(examples)

# Embaralha os exemplos restantes.
rng.shuffle(remaining_examples)

# Completa os conjuntos de validação e teste.
validation_examples.extend(remaining_examples[:VALIDATION_SIZE - len(validation_examples)])

test_start = VALIDATION_SIZE - len(validation_examples) + len(validation_examples)
# Os exemplos restantes após a validação são usados no teste.
# O índice é calculado a partir da quantidade originalmente reservada.
test_start = VALIDATION_SIZE - len(groups)

test_examples.extend(
    remaining_examples[
        test_start:test_start + TEST_SIZE - len(test_examples)
    ]
)

# O restante forma o treinamento.
train_start = test_start + TEST_SIZE - len(test_examples)
# Recalcula usando os tamanhos finais dos conjuntos.
train_start = (
    VALIDATION_SIZE - len(groups)
    + TEST_SIZE - len(groups)
)

train_examples = remaining_examples[train_start:]

# Embaralha individualmente os conjuntos.
rng.shuffle(train_examples)
rng.shuffle(validation_examples)
rng.shuffle(test_examples)

splits = DatasetDict({
    "train": dataset.from_list(train_examples),
    "validation": dataset.from_list(validation_examples),
    "test": dataset.from_list(test_examples),
})

print("\nTAMANHOS DAS DIVISÕES")

for name, data in splits.items():
    print(f"{name}: {len(data)} exemplos")

print("\nDISTRIBUIÇÃO DAS CATEGORIAS")

for name, data in splits.items():
    print(f"\n{name.upper()}")

    counts = Counter(data["category"])

    for category in sorted(groups):
        print(f"{category:<25} {counts[category]:>3}")

print("\nVERIFICAÇÃO FINAL")

assert len(splits["train"]) == TRAIN_SIZE
assert len(splits["validation"]) == VALIDATION_SIZE
assert len(splits["test"]) == TEST_SIZE

for name, data in splits.items():
    present_categories = set(data["category"])
    assert present_categories == set(groups.keys())

print("Todos os tamanhos estão corretos.")
print("Todas as categorias aparecem nos três conjuntos.")
print("Divisão concluída.")

OUTPUT_DIR = Path("data/processed")
print("\nSalvando divisões...")
splits.save_to_disk(str(OUTPUT_DIR))
print(f"Dataset salvo em: {OUTPUT_DIR.resolve()}")