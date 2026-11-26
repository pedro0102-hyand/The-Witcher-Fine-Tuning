from datasets import load_dataset
from pathlib import Path

DATASET_NAME = "FelippeTN/witcher3-dataset-ptbr"
OUTPUT_PATH = Path("data/raw/witcher3_dataset")

def main():

    print("=" * 60)
    print("DOWNLOAD E ARMAZENAMENTO DO DATASET")
    print("=" * 60)
    print(f"\nDataset: {DATASET_NAME}")

    dataset = load_dataset(DATASET_NAME)
    print("\nDataset carregado!")
    print(dataset)
    print("\nSalvando cópia local...")
    dataset.save_to_disk(str(OUTPUT_PATH))

    print(f"\nDataset salvo em: {OUTPUT_PATH}")
    print(f"Total de exemplos: {len(dataset['train'])}")
    print("\nOPERAÇÃO CONCLUÍDA")

if __name__ == "__main__":
    main()

