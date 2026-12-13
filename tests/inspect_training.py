
import transformers
import trl

from transformers import AutoTokenizer
from trl import SFTConfig

MODEL_NAME = "Qwen/Qwen3.5-0.8B"

print("TRANSFORMERS:", transformers.__version__)
print("TRL:", trl.__version__)

print("\nCarregando tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("\n" + "=" * 60)
print("CHAT TEMPLATE COMPLETO")
print("=" * 60)

print(tokenizer.chat_template)

print("\n" + "=" * 60)
print("PARÂMETROS DO SFTConfig")
print("=" * 60)

import inspect

print(inspect.signature(SFTConfig))

print("\nInspeção concluída.")
