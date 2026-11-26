from datasets import load_from_disk
from pathlib import Path
import numpy as np

RAW_PATH = Path("data/raw/witcher3_dataset")
OUTPUT_PATH = Path("data/processed")

SEED = 42
TRAIN_SIZE = 0.80
VALID_SIZE = 0.10

def main():

    print("=" * 60)
    print("PREPARAÇÃO E DIVISÃO DO DATASET")
    print("=" * 60)

    dataset = load_from_disk(str(RAW_PATH))
    data = dataset["train"].to_pandas()
    total = len(data)

    # Embaralha os índices de forma reproduzível
    rng = np.random.default_rng(SEED)
    indices = rng.permutation(total)

    # Calcula os tamanhos
    train_size = int(total * TRAIN_SIZE)
    valid_size = int(total * VALID_SIZE)

    # Divide os índices
    train_indices = indices[:train_size]
    valid_indices = indices[train_size:train_size + valid_size]
    test_indices = indices[train_size + valid_size:]

    splits = {
        "train": data.iloc[train_indices],
        "valid": data.iloc[valid_indices],
        "test": data.iloc[test_indices]
    }

    print("\nDISTRIBUIÇÃO DOS CONJUNTOS")
    for name, split in splits.items():
        print(f"{name}: {len(split)} exemplos")

    # Cria diretório de saída
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    print("\nSALVANDO ARQUIVOS")

    for name, split in splits.items():
        output_file = OUTPUT_PATH / f"{name}.jsonl"
        split.to_json(output_file, orient="records", lines=True,force_ascii=False)
        print(f"Salvo: {output_file}")

    # Verificações
    assert sum(len(split) for split in splits.values()) == total
    assert len(set(train_indices) & set(valid_indices)) == 0
    assert len(set(train_indices) & set(test_indices)) == 0
    assert len(set(valid_indices) & set(test_indices)) == 0

    print("\nVERIFICAÇÃO FINAL")
    print("Nenhum exemplo foi perdido.")
    print("Não existem exemplos repetidos entre os conjuntos.")
    print("Divisão concluída com sucesso!")

if __name__ == "__main__":
    main()



