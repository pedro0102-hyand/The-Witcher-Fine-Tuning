
import gc
import torch
from datasets import load_from_disk
from transformers import AutoTokenizer, Qwen3_5ForCausalLM
from trl import SFTConfig, SFTTrainer

MODEL_NAME = "Qwen/Qwen3.5-0.8B"
DATASET_PATH = "data/processed"


def report_memory(stage):
    allocated = torch.mps.current_allocated_memory() / (1024 ** 3)
    driver = torch.mps.driver_allocated_memory() / (1024 ** 3)
    recommended = torch.mps.recommended_max_memory() / (1024 ** 3)

    print(f"\n[{stage}]")
    print(f"MPS alocada: {allocated:.2f} GiB")
    print(f"MPS reservada pelo driver: {driver:.2f} GiB")
    print(f"Limite recomendado pelo MPS: {recommended:.2f} GiB")


# --------------------------------------------------
# 1. Verificar dispositivo
# --------------------------------------------------

if not torch.backends.mps.is_available():
    raise RuntimeError("MPS não está disponível.")

device = torch.device("mps")
print("Dispositivo:", device)


# --------------------------------------------------
# 2. Carregar tokenizer
# --------------------------------------------------

print("\nCarregando tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Adaptar o template para incluir a resposta
# do assistant e seu token de encerramento na loss.

template = tokenizer.chat_template

old_reasoning = r"""{{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content + '\n</think>\n\n' + content }}"""

new_reasoning = r"""{{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content + '\n</think>\n\n' }}{% generation %}{{- content }}{{- '<|im_end|>' }}{% endgeneration %}{{- '\n' }}"""

old_content = r"""{{- '<|im_start|>' + message.role + '\n' + content }}"""

new_content = r"""{{- '<|im_start|>' + message.role + '\n' }}{% generation %}{{- content }}{{- '<|im_end|>' }}{% endgeneration %}{{- '\n' }}"""

assert template.count(old_reasoning) == 1, (
    "Não foi possível localizar o trecho de reasoning no template."
)

assert template.count(old_content) == 1, (
    "Não foi possível localizar o trecho de content no template."
)

template = template.replace(old_reasoning, new_reasoning)
template = template.replace(old_content, new_content)

tokenizer.chat_template = template

print("Template adaptado.")


# --------------------------------------------------
# 3. Carregar dataset
# --------------------------------------------------

print("\nCarregando dataset...")
dataset = load_from_disk(DATASET_PATH)

print("Treinamento:", len(dataset["train"]), "exemplos")
print("Validação:", len(dataset["validation"]), "exemplos")
print("Teste:", len(dataset["test"]), "exemplos")


# --------------------------------------------------
# 4. Verificar memória antes do modelo
# --------------------------------------------------

report_memory("Antes de carregar o modelo")


# --------------------------------------------------
# 5. Carregar modelo
# --------------------------------------------------

print("\nCarregando modelo...")

model = Qwen3_5ForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
)

model.config.use_cache = False
model.to(device)

report_memory("Modelo carregado no MPS")


# --------------------------------------------------
# 6. Configurar treinamento
# --------------------------------------------------

print("\nConfigurando treinamento de um único passo...")

training_args = SFTConfig(
    output_dir="outputs/full-training-step-test",
    max_steps=50,
    max_length=256,

    # Uso de memória
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=1,
    gradient_checkpointing=True,

    # Otimizador e taxa de aprendizagem
    learning_rate=1e-5,
    optim="adamw_torch",

    # Precisão
    bf16=True,
    use_cpu=False,

    # Calcular loss somente na resposta do assistant
    assistant_only_loss=True,

    # Não utilizar packing neste teste
    packing=False,

    # Não executar avaliação ou salvar checkpoints
    eval_strategy="no",
    save_strategy="no",

    # Logs
    logging_strategy="steps",
    logging_steps=1,
    report_to="none",

    # Compatibilidade com MPS
    dataloader_num_workers=0,
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    processing_class=tokenizer,
)

print("\nPreparação concluída.")

report_memory("Antes do treinamento")


# --------------------------------------------------
# 7. Executar um passo de treinamento
# --------------------------------------------------

print("\nIniciando exatamente um passo...")

result = trainer.train()

print("\nTreinamento concluído.")
print("Loss:", result.training_loss)

report_memory("Após o treinamento")


# --------------------------------------------------
# 8. Verificar se o Trainer executou um passo
# --------------------------------------------------

print("\nVerificando passos executados...")

global_step = trainer.state.global_step

print("Passos registrados pelo Trainer:", global_step)

if global_step != 1:
    raise RuntimeError(
        f"Esperado exatamente 1 passo, mas foram executados {global_step}."
    )


# --------------------------------------------------
# 9. Verificar atualização do AdamW
# --------------------------------------------------

print("\nVerificando atualização do otimizador...")

if trainer.optimizer is None:
    raise RuntimeError("Otimizador não foi inicializado.")

optimizer_steps = []
state_dtypes = {}

for state in trainer.optimizer.state.values():

    for name, value in state.items():

        if torch.is_tensor(value):
            dtype = str(value.dtype)
            state_dtypes[dtype] = state_dtypes.get(dtype, 0) + 1

        if name == "step":
            if torch.is_tensor(value):
                optimizer_steps.append(value.item())
            else:
                optimizer_steps.append(value)

print("Tipos dos estados:", state_dtypes)

if not optimizer_steps:
    raise RuntimeError(
        "Nenhum estado de passo encontrado no AdamW."
    )

print("Parâmetros com estado no AdamW:", len(optimizer_steps))
print("Maior contador do otimizador:", max(optimizer_steps))

if max(optimizer_steps) < 1:
    raise RuntimeError(
        "O contador de atualização do AdamW não avançou."
    )


# --------------------------------------------------
# 10. Resultado final
# --------------------------------------------------

print("\n" + "=" * 50)
print("VALIDAÇÃO CONCLUÍDA COM SUCESSO")
print("=" * 50)

print("MPS disponível:", torch.backends.mps.is_available())
print("Precisão utilizada: BF16")
print("Modelo:", MODEL_NAME)
print("Otimizador: AdamW")
print("Passos executados:", global_step)
print("Loss:", result.training_loss)
print("Atualização do AdamW confirmada.")

print("\nTeste de um passo completo finalizado com sucesso.")


# --------------------------------------------------
# 11. Liberar recursos
# --------------------------------------------------

del trainer
del model

gc.collect()
torch.mps.empty_cache()

print("\nRecursos liberados.")
