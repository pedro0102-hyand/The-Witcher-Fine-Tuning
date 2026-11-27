from pathlib import Path
import mlx_lm

PACKAGE_PATH = Path(mlx_lm.__file__).parent

SEARCH_TERMS = [
    "lora_parameters",
    "mask_prompt",
    "messages",
    "batch_size",
    "drop_last",
    "shuffle",
]

print("=" * 65)
print("INSPEÇÃO DO MLX-LM")
print("=" * 65)
print(f"\nVersão: {mlx_lm.__version__}")
print(f"Localização: {PACKAGE_PATH}")
print("\nProcurando parâmetros e comportamentos na implementação...")

for term in SEARCH_TERMS:
    print(f"\n{'-' * 65}")
    print(f"TERMO: {term}")
    print("-" * 65)

    matches = 0

    for file_path in PACKAGE_PATH.rglob("*.py"):
        try:
            lines = file_path.read_text(encoding="utf-8").splitlines()
        except (UnicodeDecodeError, OSError):
            continue

        for line_number, line in enumerate(lines, start=1):
            if term.lower() in line.lower():
                relative_path = file_path.relative_to(PACKAGE_PATH)

                print(f"{relative_path}:{line_number}")
                print(f"  {line.strip()}")

                matches += 1

                if matches >= 8:
                    break

        if matches >= 8:
            break

    if matches == 0:
        print("Nenhuma ocorrência encontrada.")
