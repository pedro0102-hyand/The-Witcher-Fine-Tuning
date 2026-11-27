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
    "keys": [
        "self_attn.q_proj",
        "self_attn.v_proj",
    ],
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

    assert MODEL_PATH.exists(), "Modelo não encontrado."
    assert DATA_PATH.exists(), "Diretório de dados não encontrado."
    assert CONFIG["fine_tune_type"] == "lora"
    assert CONFIG["batch_size"] > 0
    assert CONFIG["iters"] > 0
    assert CONFIG["learning_rate"] > 0
    assert LORA_CONFIG["rank"] > 0
    assert 0 <= LORA_CONFIG["dropout"] < 1
    print("Configuração validada!")
    print(f"Modelo: {MODEL_PATH}")
    print(f"Dados: {DATA_PATH}")
    print(f"Adaptadores: {ADAPTER_PATH}")

if __name__ == "__main__":
    validate_config()
