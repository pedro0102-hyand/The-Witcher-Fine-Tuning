import json
from pathlib import Path
from mlx_lm import load, generate
from mlx_lm.tuner.utils import load_adapters

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "qwen3-0.6b-4bit"
ADAPTER_PATH = PROJECT_ROOT / "adapters" / "witcher3-lora"
OUTPUT_PATH = PROJECT_ROOT / "results" / "finetuned" / "finetuned_responses.json"
MAX_TOKENS = 384

SYSTEM_PROMPT = (
    "Você é um assistente especializado no universo de "
    "The Witcher 3: Wild Hunt. Responda em português, "
    "com clareza, precisão e informações relevantes."
)

QUESTIONS = [
    {
        "id": 1,
        "category": "personagens",
        "question": "Quem é Geralt de Rivia?"
    },
    {
        "id": 2,
        "category": "personagens",
        "question": "Qual é a relação entre Geralt e Ciri?"
    },
    {
        "id": 3,
        "category": "personagens",
        "question": "Quem é Yennefer de Vengerberg?"
    },
    {
        "id": 4,
        "category": "lore",
        "question": "O que é a Caçada Selvagem?"
    },
    {
        "id": 5,
        "category": "mecanicas",
        "question": "Para que servem os sinais dos bruxos?"
    },
    {
        "id": 6,
        "category": "mecanicas",
        "question": "Como funcionam as poções dos bruxos?"
    },
    {
        "id": 7,
        "category": "faccoes",
        "question": "O que caracteriza a Escola do Lobo?"
    },
    {
        "id": 8,
        "category": "gwent",
        "question": "Como funciona o jogo de Gwent?"
    },
    {
        "id": 9,
        "category": "missoes",
        "question": "Quem é o Barão Sangrento?"
    },
    {
        "id": 10,
        "category": "locais",
        "question": "O que caracteriza as Ilhas Skellige?"
    }
]

def main():

    print("=" * 60)
    print("AVALIAÇÃO DO MODELO AJUSTADO COM LoRA")
    print("=" * 60)
    print("\nCarregando modelo base...")
    model, tokenizer = load(str(MODEL_PATH))
    print("Modelo base carregado!")
    print("\nCarregando adaptadores LoRA...")
    load_adapters(model, str(ADAPTER_PATH))
    print("Adaptadores carregados!\n")
    results = []

    for item in QUESTIONS:
        print("=" * 60)
        print(f"PERGUNTA {item['id']}/10")
        print(f"Categoria: {item['category']}")
        print(item["question"])

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": item["question"]}
        ]

        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt = True, enable_thinking = False)
        response = generate(model, tokenizer, prompt = prompt, max_tokens = MAX_TOKENS, verbose = False)
        print("\nResposta:")
        print(response)

        results.append({
            **item,
            "response": response
        })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(results, file,ensure_ascii = False,indent = 4)
    print("\n" + "=" * 60)
    print("AVALIAÇÃO CONCLUÍDA")
    print(f"Perguntas avaliadas: {len(results)}")
    print(f"Resultados salvos em: {OUTPUT_PATH}")
    print("=" * 60)

if __name__ == "__main__":
    main()
