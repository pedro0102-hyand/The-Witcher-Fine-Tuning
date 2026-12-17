from transformers import AutoTokenizer

MODEL_NAME = "Qwen/Qwen3.5-0.8B"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
template = tokenizer.chat_template
lines = template.splitlines()

print("=" * 70)
print("TRECHOS DO TEMPLATE RELACIONADOS AO ASSISTENTE E AO ENCERRAMENTO")
print("=" * 70)

for i, line in enumerate(lines):
    if (
        "message.role == 'assistant'" in line
        or 'message.role == "assistant"' in line
        or "<|im_end|>" in line
        or "generation" in line
    ):
        start = max(0, i - 3)
        end = min(len(lines), i + 4)

        print(f"\n--- Linhas {start + 1} a {end} ---")

        for j in range(start, end):
            print(f"{j + 1:03}: {lines[j]}")
