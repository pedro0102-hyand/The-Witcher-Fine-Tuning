from collections import Counter
from datasets import load_dataset
import json
import statistics

DATASET_NAME = "FelippeTN/witcher3-dataset-ptbr"

def main():

    print("=" * 60)
    print("ANÁLISE EXPLORATÓRIA DO DATASET")
    print("=" * 60)

    dataset = load_dataset(DATASET_NAME)
    data = dataset["train"]
    categories = Counter()
    roles = Counter()
    message_counts = []
    conversation_lengths = []
    invalid_examples = []
    duplicates = Counter()

    for example in data:
        example_id = example["id"]
        categories[example["category"]] += 1

        messages = example["messages"]
        message_counts.append(len(messages))

        conversation_text = json.dumps(messages, ensure_ascii=False,sort_keys=True)
        duplicates[conversation_text] += 1

        total_chars = 0
        example_roles = []

        for message in messages:
            role = message.get("role")
            content = message.get("content")

            roles[role] += 1
            example_roles.append(role)

            if not isinstance(content, str) or not content.strip():
                invalid_examples.append(example_id)

            if isinstance(content, str):
                total_chars += len(content)

        conversation_lengths.append(total_chars)

        if "user" not in example_roles or "assistant" not in example_roles:
            invalid_examples.append(example_id)

    duplicate_count = sum(count - 1 for count in duplicates.values() if count > 1)
    print("\n1. DISTRIBUIÇÃO POR CATEGORIA")
    for category, count in categories.most_common():
        percentage = count / len(data) * 100
        print(f"{category}: {count} ({percentage:.2f}%)")

    print("\n2. DISTRIBUIÇÃO DE PAPÉIS")
    for role, count in roles.items():
        print(f"{role}: {count}")

    print("\n3. QUANTIDADE DE MENSAGENS POR CONVERSA")
    print(f"Mínimo: {min(message_counts)}")
    print(f"Máximo: {max(message_counts)}")
    print(f"Média: {statistics.mean(message_counts):.2f}")

    print("\n4. COMPRIMENTO DAS CONVERSAS (CARACTERES)")
    print(f"Mínimo: {min(conversation_lengths)}")
    print(f"Máximo: {max(conversation_lengths)}")
    print(f"Média: {statistics.mean(conversation_lengths):.2f}")
    print(f"Mediana: {statistics.median(conversation_lengths):.2f}")

    print("\n5. QUALIDADE DOS DADOS")
    print(f"Exemplos com possíveis inconsistências: {len(set(invalid_examples))}")
    print(f"Exemplos duplicados além da primeira ocorrência: {duplicate_count}")

    if invalid_examples:
        print("IDs com possíveis inconsistências:", sorted(set(invalid_examples)))
    print("\nANÁLISE CONCLUÍDA")

if __name__ == "__main__":
    main()
