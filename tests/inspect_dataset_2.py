from datasets import load_dataset

DATASET_NAME = "FelippeTN/witcher3-dataset-ptbr"

print("Carregando dataset...")
dataset = load_dataset(DATASET_NAME)
print("\n" + "=" * 60)
print("ESTRUTURA DO DATASET")
print("=" * 60)
print(dataset)

for split_name, split_data in dataset.items():
    print(f"\n{'=' * 60}")
    print(f"DIVISÃO: {split_name}")
    print("=" * 60)

    print("Quantidade de exemplos:", len(split_data))
    print("Colunas:", split_data.column_names)
    print("Características:", split_data.features)

    print("\nPrimeiros 3 exemplos:")

    for i, example in enumerate(split_data.select(range(min(3, len(split_data))))):
        print(f"\n--- EXEMPLO {i + 1} ---")

        for key, value in example.items():
            print(f"\n{key}:")
            print(repr(value)[:1500])

print("\nInspeção concluída.")
