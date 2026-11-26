from pathlib import Path
from huggingface_hub import snapshot_download
from mlx_lm import load

MODEL_NAME = "mlx-community/Qwen3-0.6B-4bit"
MODEL_PATH = Path("models/qwen3-0.6b-4bit")

def download_model():

    print("=" * 60)
    print("DOWNLOAD DO MODELO")
    print("=" * 60)
    print(f"\nModelo: {MODEL_NAME}")
    print(f"Destino: {MODEL_PATH}")

    MODEL_PATH.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=MODEL_NAME,local_dir=str(MODEL_PATH))
    print("\nDownload concluído!")
    print(f"Modelo armazenado em: {MODEL_PATH.resolve()}")

def test_model():

    print("\n" + "=" * 60)
    print("TESTE DE CARREGAMENTO")
    print("=" * 60)
    print("\nCarregando modelo com MLX-LM...")

    model, tokenizer = load(str(MODEL_PATH))
    print("\nModelo carregado com sucesso!")
    print(f"Classe do modelo: {type(model).__name__}")
    print(f"Classe do tokenizer: {type(tokenizer).__name__}")
    print(f"Chat template disponível: {tokenizer.chat_template is not None}")

def main():

    download_model()
    test_model()
    print("\n" + "=" * 60)
    print("OPERAÇÃO CONCLUÍDA COM SUCESSO!")
    print("=" * 60)

if __name__ == "__main__":
    main()
