from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "qwen3-0.6b-4bit"
DATA_PATH = PROJECT_ROOT / "data" / "processed"
ADAPTER_PATH = PROJECT_ROOT / "adapters" / "witcher3-lora"

MODEL_CONFIG = {
    "model": str(MODEL_PATH),
    "fine_tune_type": "lora",
}

LORA_CONFIG = {
    "rank": 8,
    "scale": 20.0,
    "dropout": 0.0,
}


TRAINING_CONFIG = {

    "train": True,
    "data": str(DATA_PATH),
    "optimizer": "adam",
    "batch_size": 2,
    "iters": 200,
    "learning_rate": 1e-5,
    "num_layers": 8,
    "max_seq_length": 1024,
    "steps_per_report": 10,
    "steps_per_eval": 25,
    "val_batches": 5,
    "save_every": 50,
    "grad_checkpoint": True,
    "grad_accumulation_steps": 1,
    "mask_prompt": True,
    "seed": 42,
    "adapter_path": str(ADAPTER_PATH),
    "test": False,

}

CONFIG = {
    **MODEL_CONFIG,
    **TRAINING_CONFIG,
    "lora_parameters": LORA_CONFIG,
}

def validate_config():

    required_files = [
        DATA_PATH / "train.jsonl",
        DATA_PATH / "valid.jsonl",
        DATA_PATH / "test.jsonl",
    ]

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modelo não encontrado: {MODEL_PATH}"
        )

    for file in required_files:
        if not file.exists():
            raise FileNotFoundError(
                f"Arquivo do dataset não encontrado: {file}"
            )

    assert CONFIG["fine_tune_type"] == "lora"
    assert CONFIG["batch_size"] > 0
    assert CONFIG["iters"] > 0
    assert CONFIG["learning_rate"] > 0
    assert LORA_CONFIG["rank"] > 0
    assert LORA_CONFIG["scale"] > 0
    assert 0 <= LORA_CONFIG["dropout"] < 1
    assert CONFIG["num_layers"] > 0
    assert CONFIG["max_seq_length"] > 0
    print("=" * 55)
    print("CONFIGURAÇÃO LoRA VALIDADA")
    print("=" * 55)
    print(f"Modelo: {MODEL_PATH.name}")
    print(f"Técnica: {CONFIG['fine_tune_type']}")
    print(f"Dataset: {DATA_PATH}")
    print(f"Adapter: {ADAPTER_PATH}")

    print("\nParâmetros LoRA:")
    for key, value in LORA_CONFIG.items():
        print(f"  {key}: {value}")

    print("\nParâmetros de treinamento:")
    for key, value in TRAINING_CONFIG.items():
        print(f"  {key}: {value}")
    print("\nTodos os caminhos e parâmetros foram validados.")

if __name__ == "__main__":
    validate_config()

