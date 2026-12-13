from datasets import load_from_disk

DATASET_PATH = "data/processed"

print("Carregando dataset processado...")
dataset = load_from_disk(DATASET_PATH)
print("\nEstrutura:")
print(dataset)

expected_sizes = {
    "train": 437,
    "validation": 54,
    "test": 56,
}

for split_name, expected_size in expected_sizes.items():
    split = dataset[split_name]

    print(f"\n{split_name.upper()}")
    print("Quantidade:", len(split))
    print("Colunas:", split.column_names)

    assert len(split) == expected_size

    print("Primeiro exemplo:")
    print(split[0]["messages"])

print("\nTodos os conjuntos foram carregados corretamente.")
