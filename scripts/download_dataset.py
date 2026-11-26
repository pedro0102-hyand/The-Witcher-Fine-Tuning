from datasets import load_dataset

DATASET_NAME = "FelippeTN/witcher3-dataset-ptbr"

def main():
    
    print("=" * 60)
    print("DOWNLOAD E INSPEÇÃO DO DATASET")
    print("=" * 60)
    print(f"\nDataset: {DATASET_NAME}")
    print("\nCarregando dataset...")

    dataset = load_dataset(DATASET_NAME)
    print("\nDataset carregado com sucesso!")
    print(dataset)

    train_data = dataset["train"]
    print("\nQuantidade de exemplos:", len(train_data))
    print("Colunas disponíveis:", train_data.column_names)

    print("\nPRIMEIRO EXEMPLO")
    print("-" * 60)
    print(train_data[0])
    print("\nINSPEÇÃO CONCLUÍDA")

if __name__ == "__main__":
    main()
