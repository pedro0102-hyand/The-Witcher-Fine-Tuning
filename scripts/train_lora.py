import argparse
import subprocess
import sys
import tempfile
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from configs.lora_config import CONFIG, validate_config

def prepare_config_file():

    temporary_directory = tempfile.TemporaryDirectory()
    config_path = Path(temporary_directory.name) / "lora_config.yaml"
    with open(config_path, "w", encoding="utf-8") as file:
        yaml.safe_dump(CONFIG, file, sort_keys = False)
    return temporary_directory, config_path

def main():

    parser = argparse.ArgumentParser(description = "Preparação e execução do fine-tuning LoRA.")
    parser.add_argument("--start", action = "store_true",help = "Inicia efetivamente o treinamento.")
    args = parser.parse_args()

    print("=" * 60)
    print("PREPARAÇÃO DO FINE-TUNING LoRA")
    print("=" * 60)
    validate_config()
    temporary_directory, config_path = prepare_config_file()

    command = [
        sys.executable,
        "-m",
        "mlx_lm.lora",
        "-c",
        str(config_path),
    ]

    print("\nComando preparado:")
    print(" ".join(command))

    if not args.start:
        print("\nModo de preparação.")
        print("O treinamento NÃO foi iniciado.")
        print("\nPara iniciar posteriormente, execute:")
        print("python scripts/train_lora.py --start")
        temporary_directory.cleanup()
        return
    print("\nIniciando treinamento...\n")

    try:
        subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            check=True,
        )
    finally:
        temporary_directory.cleanup()

if __name__ == "__main__":
    main()
