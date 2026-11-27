import json
from pathlib import Path
from collections import Counter

DATASET_DIR = Path("data/processed")

SPLITS = ["train", "valid", "test"]
EXPECTED_ROLES = ["system", "user", "assistant"]


def validate_split(split_name):
    file_path = DATASET_DIR / f"{split_name}.jsonl"
    print(f"\nValidando {split_name}.jsonl...")

    if not file_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {file_path}")

    total = 0
    categories = Counter()

    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                raise ValueError(f"Linha vazia em {split_name}.jsonl: {line_number}")

            try:
                example = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"JSON inválido em {split_name}.jsonl, "f"linha {line_number}: {error}")

            if "messages" not in example:
                raise ValueError(f"Campo messages ausente na linha {line_number}")

            messages = example["messages"]
            roles = [message.get("role") for message in messages]

            if roles != EXPECTED_ROLES:
                raise ValueError(
                    f"Sequência de mensagens inválida na linha {line_number}: "
                    f"{roles}"
                )

            for message in messages:
                if not message.get("content", "").strip():
                    raise ValueError(
                        f"Mensagem vazia na linha {line_number}"
                    )

            if "id" not in example or "category" not in example:
                raise ValueError(
                    f"Campos id ou category ausentes na linha {line_number}"
                )

            total += 1
            categories[example["category"]] += 1

    print(f"Exemplos validados: {total}")
    print("Estrutura de mensagens: correta")
    print("Categorias:", len(categories))
    print("Resultado: OK")

    return total

def main():

    print("=" * 60)
    print("VALIDAÇÃO DE COMPATIBILIDADE COM MLX-LM")
    print("=" * 60)

    totals = {}

    for split in SPLITS:
        totals[split] = validate_split(split)

    print("\n" + "=" * 60)
    print("RESUMO FINAL")
    print("=" * 60)

    for split, total in totals.items():
        print(f"{split}: {total} exemplos")
    print(f"Total: {sum(totals.values())} exemplos")

    assert totals["train"] == 437
    assert totals["valid"] == 54
    assert totals["test"] == 56
    print("\nTodos os arquivos passaram na validação!")
    print("Dataset pronto para MLX-LM.")

if __name__ == "__main__":
    main()
