
import torch
from datasets import load_from_disk
from transformers import AutoTokenizer, Qwen3_5ForCausalLM
from trl import SFTConfig, SFTTrainer

MODEL_NAME = "Qwen/Qwen3.5-0.8B"
DATASET_PATH = "data/processed"

print("Carregando tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Carregando dataset...")
dataset = load_from_disk(DATASET_PATH)

# Adaptar template para incluir resposta e encerramento na máscara.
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

print("Template adaptado.")

print("\nCarregando modelo...")
model = Qwen3_5ForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
)

model.config.use_cache = False

print("\nConfigurando SFTTrainer...")

training_args = SFTConfig(
    output_dir="outputs/sft-preparation-test",
    max_length=256,
    assistant_only_loss=True,
    packing=False,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    report_to="none",
    use_cpu=True,
    bf16=False,
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    processing_class=tokenizer,
)

print("\nPreparação concluída.")

print("\nColunas processadas:")
print(trainer.train_dataset.column_names)

example = trainer.train_dataset[0]

assert "input_ids" in example
assert "labels" in example

input_ids = example["input_ids"]
labels = example["labels"]

assert len(input_ids) == len(labels)

active_labels = [label for label in labels if label != -100]

print("\nResultado dos labels:")
print("Total de tokens:", len(input_ids))
print("Tokens considerados na loss:", len(active_labels))
print("Tokens ignorados:", len(labels) - len(active_labels))

# Confirmar que o token de encerramento participa da loss.
end_token_id = tokenizer.convert_tokens_to_ids("<|im_end|>")

assert end_token_id in active_labels, (
    "O token <|im_end|> não foi incluído nos labels."
)

print("\nToken de encerramento encontrado nos labels.")

print("\nConteúdo considerado na loss:")
print(tokenizer.decode(active_labels, skip_special_tokens=False))

print("\nTestando o data collator...")
batch = trainer.data_collator([example])

batch_labels = batch["labels"][0]
batch_active = batch_labels[batch_labels != -100]

assert end_token_id in batch_active.tolist()

print("Tokens ativos após o data collator:", batch_active.numel())
print("Token <|im_end|> preservado pelo data collator.")

print("\nTodos os testes de preparação passaram.")

