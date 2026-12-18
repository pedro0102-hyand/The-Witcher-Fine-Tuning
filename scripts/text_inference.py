import gc
import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

MODEL_PATH = "outputs/qwen3.5-witcher-full"
BASE_MODEL = "Qwen/Qwen3.5-0.8B"

MAX_NEW_TOKENS = 512

SYSTEM_PROMPT = (
    "Você é um especialista no universo de The Witcher 3: "
    "Wild Hunt, com conhecimento profundo sobre personagens, "
    "lore, facções, bestiário, mecânicas de jogo, missões e itens. "
    "Responda em português, com clareza e precisão. "
    "Não invente informações quando não souber a resposta."
)


if not torch.backends.mps.is_available():
    raise RuntimeError("MPS não está disponível.")
device = torch.device("mps")

print("=" * 60)
print("TESTE DE GERACAO DE TEXTO - THE WITCHER 3")
print("=" * 60)
print("\nCarregando tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
print("\nCarregando modelo fine-tuned...")

model = Qwen3_5ForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
model.to(device)
model.eval()

print("\nModelo carregado com sucesso!")
print("Dispositivo:", device)

# ============================================================
# LOOP DE PERGUNTAS
# ============================================================

print("\nDigite uma pergunta sobre The Witcher 3.")
print("Digite 'sair' para encerrar.\n")

while True:

    question = input("Você: ").strip()

    if question.lower() in ["sair", "exit", "quit"]:
        break

    if not question:
        continue

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": question,
        },
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )

    inputs = inputs.to(device)

    print("\nGerando resposta...\n")

    with torch.inference_mode():

        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=(
                tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None
                else tokenizer.eos_token_id
            ),
        )

    generated_tokens = output[0, inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

    print("=" * 60)
    print("RESPOSTA DO MODELO")
    print("=" * 60)
    print(answer)
    print("=" * 60)
    del inputs, output, generated_tokens
    gc.collect()
    torch.mps.empty_cache()

print("\nEncerrando modelo...")
del model
gc.collect()
torch.mps.empty_cache()
print("Teste finalizado.")
