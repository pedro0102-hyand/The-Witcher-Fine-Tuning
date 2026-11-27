import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASELINE_PATH = (PROJECT_ROOT / "results" / "baseline" / "baseline_responses.json")
FINETUNED_PATH = (PROJECT_ROOT / "results" / "finetuned" / "finetuned_responses.json")

def load_results(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main():

    baseline = load_results(BASELINE_PATH)
    finetuned = load_results(FINETUNED_PATH)

    baseline_by_id = {
        item["id"]: item for item in baseline
    }

    finetuned_by_id = {
        item["id"]: item for item in finetuned
    }

    print("=" * 80)
    print("COMPARAÇÃO: MODELO BASE VS MODELO FINE-TUNED")
    print("=" * 80)

    for question_id in sorted(baseline_by_id):
        base = baseline_by_id[question_id]
        tuned = finetuned_by_id[question_id]
        print("\n" + "=" * 80)
        print(f"PERGUNTA {question_id} - {base['category']}")
        print(base["question"])
        print("\n[BASELINE]")
        print(base["response"])
        print("\n[ FINE-TUNED ]")
        print(tuned["response"])
        print("\n[COMPARAÇÃO]")
        print(
            f"Caracteres - Base: {len(base['response'])} | "
            f"Fine-tuned: {len(tuned['response'])}"
        )

    print("\n" + "=" * 80)
    print("COMPARAÇÃO CONCLUÍDA")
    print("=" * 80)

if __name__ == "__main__":
    main()
