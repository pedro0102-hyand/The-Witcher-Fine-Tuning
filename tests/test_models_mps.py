import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

MODEL_NAME = "Qwen/Qwen3.5-0.8B"

print("Carregando tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Carregando modelo em BF16...")
model = Qwen3_5ForCausalLM.from_pretrained(MODEL_NAME, torch_dtype = torch.bfloat16, low_cpu_mem_usage = True)
print("Movendo modelo para MPS...")
model.to("mps")
model.eval()

print("Preparando entrada...")
inputs = tokenizer("Explique quem é Geralt de Rívia em The Witcher 3.", return_tensors="pt",).to("mps")

print("Executando inferência...")
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens = 60, do_sample = False)

response = tokenizer.decode(outputs[0], skip_special_tokens = True)
print("\nResposta do modelo:")
print(response)
print("\nMemória MPS alocada:",
      round(torch.mps.current_allocated_memory() / 1024**3, 2), "GB")
print("Teste concluído.")
