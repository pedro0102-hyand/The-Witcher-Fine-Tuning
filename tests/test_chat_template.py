from datasets import load_from_disk
from transformers import AutoTokenizer

MODEL_NAME = "Qwen/Qwen3.5-0.8B"
DATASET_PATH = "data/processed"

print("Carregando tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
print("Carregando dataset...")
dataset = load_from_disk(DATASET_PATH)
example = dataset["train"][0]

print("\nMensagens originais:")
for message in example["messages"]:
    print(f"\n{message['role']}:")
    print(message["content"])
print("\nAplicando chat template...")

formatted = tokenizer.apply_chat_template(example["messages"], tokenize=False, add_generation_prompt=False)
print("\nCONVERSA FORMATADA:")
print(formatted)
print("\nTokenizando conversa...")
tokens = tokenizer(formatted, add_special_tokens=False)
print("Quantidade de tokens:", len(tokens["input_ids"]))
print("Token IDs (primeiros 30):")
print(tokens["input_ids"][:30])
print("\nTeste do chat template concluído.")
