from pathlib import Path
import mlx_lm

PACKAGE_PATH = Path(mlx_lm.__file__).parent

SOURCE_RANGES = {
    "lora.py": [
        (85, 160),
        (225, 255),
        (280, 390),
    ],
    "tuner/utils.py": [
        (1, 125),
    ],
    "tuner/datasets.py": [
        (178, 290),
    ],
}

print("=" * 70)
print("INSPEÇÃO FINAL DO MLX-LM")
print(f"Versão: {mlx_lm.__version__}")
print("=" * 70)

for relative_path, ranges in SOURCE_RANGES.items():
    file_path = PACKAGE_PATH / relative_path
    print(f"\n\n{'=' * 70}")
    print(f"ARQUIVO: {relative_path}")
    print("=" * 70)

    if not file_path.exists():
        print("Arquivo não encontrado.")
        continue
    lines = file_path.read_text(encoding="utf-8").splitlines()

    for start, end in ranges:
        print(f"\n--- Linhas {start} a {end} ---")
        for number in range(start, min(end, len(lines)) + 1):
            print(f"{number:4}: {lines[number - 1]}")

