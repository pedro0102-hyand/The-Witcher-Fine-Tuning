import torch
from transformers import Qwen3_5ForCausalLM

MODEL_NAME = "Qwen/Qwen3.5-0.8B"
print("Carregando modelo...")

model = Qwen3_5ForCausalLM.from_pretrained(MODEL_NAME, torch_dtype = torch.bfloat16,low_cpu_mem_usage = True)
model.to("mps")
model.config.use_cache = False
model.train()

print("Criando otimizador AdamW...")
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
print("Preparando entrada...")
input_ids = torch.tensor([[814, 20139, 1092, 19322, 3045, 1503]], device="mps")

print("Executando forward...")

outputs = model(input_ids=input_ids, labels=input_ids)
loss = outputs.loss
print("Loss inicial:", loss.item())
print("Executando backward...")
loss.backward()
print("Atualizando parâmetros...")
optimizer.step()
optimizer.zero_grad(set_to_none=True)

print("Atualização concluída!")

print(
    "Memória MPS:",
    round(torch.mps.current_allocated_memory() / 1024**3, 2),
    "GB",
)

print("Teste do AdamW concluído.")
