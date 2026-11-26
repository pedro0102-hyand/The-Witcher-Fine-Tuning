from pathlib import Path
from mlx_lm import load, generate

MODEL_PATH = Path("models/qwen3-0.6b-4bit")
MAX_TOKENS = 512

SYSTEM_PROMPT = (
    "Você é um assistente especializado no universo de The Witcher 3: "
    "Wild Hunt. Responda de maneira clara e informativa."
)

def main():
    print("=" * 60)
    print("INFERÊNCIA - MODELO BASE")
    print("=" * 60)

    print("\nCarregando modelo...")
    model, tokenizer = load(str(MODEL_PATH))
    print("Modelo carregado!\n")
    question = input("Digite sua pergunta sobre The Witcher 3: ").strip()

    if not question:
        print("Nenhuma pergunta foi informada.")
        return

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question}
    ]

    prompt = tokenizer.apply_chat_template(messages,add_generation_prompt=True, enable_thinking = False)
    print("\nGerando resposta...\n")
    print("-" * 60)

    response = generate(model, tokenizer, prompt=prompt, max_tokens=MAX_TOKENS,verbose=True)
    print("\n" + "-" * 60)
    print("RESPOSTA DO MODELO")
    print("-" * 60)
    print(response)

if __name__ == "__main__":
    main()
