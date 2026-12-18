import gc
import os
import torch
from datasets import load_from_disk
from transformers import AutoTokenizer, Qwen3_5ForCausalLM
from trl import SFTConfig, SFTTrainer


# ==================================================
# CONFIGURAÇÕES
# ==================================================

MODEL_NAME = "Qwen/Qwen3.5-0.8B"
DATASET_PATH = "data/processed"
OUTPUT_DIR = "outputs/qwen3.5-witcher-full"

NUM_EPOCHS = 3
MAX_LENGTH = 256

BATCH_SIZE = 1
GRADIENT_ACCUMULATION = 4

LEARNING_RATE = 1e-5
WARMUP_STEPS = 16


# ==================================================
# MONITORAMENTO DE MEMÓRIA
# ==================================================

def report_memory(stage):
    allocated = torch.mps.current_allocated_memory() / (1024 ** 3)
    driver = torch.mps.driver_allocated_memory() / (1024 ** 3)
    recommended = torch.mps.recommended_max_memory() / (1024 ** 3)

    print(f"\n[{stage}]", flush=True)
    print(f"MPS alocada: {allocated:.2f} GiB", flush=True)
    print(f"MPS driver: {driver:.2f} GiB", flush=True)
    print(f"Limite recomendado: {recommended:.2f} GiB", flush=True)


# ==================================================
# VERIFICAR DISPOSITIVO
# ==================================================

if not torch.backends.mps.is_available():
    raise RuntimeError("MPS não está disponível.")

device = torch.device("mps")

print("=" * 60, flush=True)
print("FULL FINE-TUNING - THE WITCHER 3", flush=True)
print("=" * 60, flush=True)

print("Dispositivo:", device, flush=True)
print("Modelo:", MODEL_NAME, flush=True)


# ==================================================
# CARREGAR E ADAPTAR TOKENIZER
# ==================================================

print("\nCarregando tokenizer...", flush=True)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

template = tokenizer.chat_template

old_reasoning = r"""{{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content + '\n</think>\n\n' + content }}"""

new_reasoning = r"""{{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content + '\n</think>\n\n' }}{% generation %}{{- content }}{{- '<|im_end|>' }}{% endgeneration %}{{- '\n' }}"""

old_content = r"""{{- '<|im_start|>' + message.role + '\n' + content }}"""

new_content = r"""{{- '<|im_start|>' + message.role + '\n' }}{% generation %}{{- content }}{{- '<|im_end|>' }}{% endgeneration %}{{- '\n' }}"""

assert template.count(old_reasoning) == 1
assert template.count(old_content) == 1

template = template.replace(old_reasoning, new_reasoning)
template = template.replace(old_content, new_content)

tokenizer.chat_template = template

print("Template adaptado.", flush=True)


# ==================================================
# CARREGAR DATASET
# ==================================================

print("\nCarregando dataset...", flush=True)

dataset = load_from_disk(DATASET_PATH)

train_dataset = dataset["train"]
eval_dataset = dataset["validation"]

print("Treinamento:", len(train_dataset), flush=True)
print("Validação:", len(eval_dataset), flush=True)
print("Teste reservado:", len(dataset["test"]), flush=True)


# ==================================================
# CARREGAR MODELO
# ==================================================

report_memory("Antes do modelo")

print("\nCarregando modelo...", flush=True)

model = Qwen3_5ForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
)

model.config.use_cache = False
model.to(device)

report_memory("Modelo carregado")


# ==================================================
# CONFIGURAR TREINAMENTO
# ==================================================

print("\nConfigurando Full Fine-Tuning...", flush=True)

training_args = SFTConfig(
    output_dir=OUTPUT_DIR,

    # Épocas
    num_train_epochs=NUM_EPOCHS,

    # Sequências
    max_length=MAX_LENGTH,
    packing=False,

    # Batch
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION,

    # Memória
    gradient_checkpointing=True,

    # Otimizador
    optim="adamw_torch",
    learning_rate=LEARNING_RATE,
    lr_scheduler_type="cosine",
    warmup_steps=WARMUP_STEPS,
    weight_decay=0.01,
    max_grad_norm=1.0,

    # Precisão
    bf16=True,
    use_cpu=False,

    # Loss somente no assistant
    assistant_only_loss=True,

    # Avaliação e checkpoints
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,

    # Logs
    logging_strategy="steps",
    logging_steps=10,
    disable_tqdm=True,
    report_to="none",

    # MPS
    dataloader_num_workers=0,
    dataloader_pin_memory=False,

    # Reprodutibilidade
    seed=42,
    data_seed=42,
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    processing_class=tokenizer,
)

print("\nTrainer preparado.", flush=True)

report_memory("Antes do treinamento")


# ==================================================
# EXECUTAR TREINAMENTO
# ==================================================

print("\n" + "=" * 60, flush=True)
print("INICIANDO FULL FINE-TUNING", flush=True)
print("=" * 60, flush=True)

result = trainer.train()

print("\nTreinamento concluído.", flush=True)
print("Loss média de treinamento:", result.training_loss, flush=True)
print("Passos executados:", trainer.state.global_step, flush=True)

report_memory("Após treinamento")


# ==================================================
# AVALIAÇÃO FINAL
# ==================================================

print("\nExecutando avaliação final...", flush=True)

evaluation = trainer.evaluate()

for key, value in evaluation.items():
    print(f"{key}: {value}", flush=True)


# ==================================================
# SALVAR MODELO FINAL
# ==================================================

print("\nSalvando modelo final...", flush=True)

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("Modelo salvo em:", OUTPUT_DIR, flush=True)

report_memory("Após salvamento")


# ==================================================
# LIBERAR RECURSOS
# ==================================================

del trainer
del model

gc.collect()
torch.mps.empty_cache()

print("\n" + "=" * 60, flush=True)
print("FINE-TUNING FINALIZADO", flush=True)
print("=" * 60, flush=True)

report_memory("Recursos após liberação")
