import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

MODEL_NAME = "Qwen/Qwen3.5-0.8B"
DEVICE = "mps"

print("Carregando tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Carregando modelo...")
model = Qwen3_5ForCausalLM.from_pretrained(MODEL_NAME, torch_dtype = torch.bfloat16, low_cpu_mem_usage = True)
model.to(DEVICE)
model.config.use_cache = False
model.train()

print("Preparando dados...")
inputs = tokenizer("Geralt de Rívia é um bruxo que vive no universo de The Witcher.", return_tensors = "pt", truncation = True, max_length = 128).to(DEVICE)

print("Executando forward...")
outputs = model(**inputs,labels = inputs["input_ids"])
loss = outputs.loss
print("Loss:", loss.item())
print("Executando backward...")
loss.backward()

print("Gradientes calculados:",
      any(p.grad is not None for p in model.parameters()))

print("Memória MPS alocada:",
      round(torch.mps.current_allocated_memory() / 1024**3, 2),
      "GB")

print("Teste de treinamento concluído.")
