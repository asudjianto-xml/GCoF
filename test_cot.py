import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_PROJECT_ROOT = Path(__file__).resolve().parent
model_path = os.environ.get(
    "GCOF_MODEL_PATH",
    str(_PROJECT_ROOT / "models"
        / "models--deepseek-ai--DeepSeek-R1-Distill-Qwen-7B"
        / "snapshots" / "916b56a44061fd5cd7d6a8fb632557ed4f724f60"),
)

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_path)

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

prompt = "A farmer has 17 sheep. All but 9 run away. How many sheep does the farmer have left?"

messages = [{"role": "user", "content": prompt}]
input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

print(f"\nPrompt: {prompt}\n")
print("Generating response...\n")

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=2048,
        temperature=0.6,
        top_p=0.95,
        do_sample=True,
    )

# Decode only the generated tokens (skip the input)
generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
full_response = tokenizer.decode(generated_tokens, skip_special_tokens=True)

# The model often starts reasoning immediately (the chat template may already
# include <think>), so the generated text may begin with the reasoning directly
# and only contain a closing </think> tag.
if "</think>" in full_response:
    think_end = full_response.index("</think>")
    # Strip a leading <think> if present
    cot_raw = full_response[:think_end]
    if "<think>" in cot_raw:
        cot_raw = cot_raw[cot_raw.index("<think>") + len("<think>"):]
    cot_trace = cot_raw.strip()
    final_answer = full_response[think_end + len("</think>"):].strip()
else:
    cot_trace = "(No explicit CoT trace found)"
    final_answer = full_response.strip()

print("=" * 60)
print("CHAIN-OF-THOUGHT TRACE")
print("=" * 60)
print(cot_trace)
print()
print("=" * 60)
print("FINAL ANSWER")
print("=" * 60)
print(final_answer)
