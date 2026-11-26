import json
from pathlib import Path

DATASET_DIR = Path("data/processed")

def inspect_split(split_name):

    file_path = DATASET_DIR / f"{split_name}.jsonl"
    print("\n" + "=" * 65)
    print(f"INSPEÇÃO: {split_name.upper()}")
    print("=" * 65)

    if not file_path.exists():
        print(f"Arquivo não encontrado: {file_path}")
        return

    with file_path.open("r", encoding="utf-8") as file:
        first_line = file.readline()

    if not first_line:
        print("Arquivo vazio.")
        return

    example = json.loads(first_line)
    print("\nCampos disponíveis:")
    print(list(example.keys()))
    print("\nID:", example.get("id"))
    print("Categoria:", example.get("category"))
    print("\nMensagens:")

    messages = example.get("messages", [])
    for message in messages:
        print(f"\n[{message.get('role', 'SEM ROLE')}]")
        print(message.get("content", "SEM CONTEÚDO"))
    print("\nQuantidade de mensagens:", len(messages))

def main():

    print("INSPEÇÃO DOS DATASETS PROCESSADOS")
    for split in ["train", "valid", "test"]:
        inspect_split(split)
    print("\n\nINSPEÇÃO CONCLUÍDA!")

if __name__ == "__main__":
    main()
