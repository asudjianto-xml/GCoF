"""Model and tokenizer loading, prompt preparation."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import MODEL_PATH


def load_model_and_tokenizer(model_path: str = MODEL_PATH):
    """Load the DeepSeek-R1-Distill-Qwen-7B model and tokenizer.

    Returns (model, tokenizer) with model in bfloat16 on GPU.
    """
    print(f"Loading tokenizer from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    print(f"Loading model (bfloat16, device_map=auto)...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    print(f"Model loaded. Device: {model.device}")
    return model, tokenizer


def prepare_prompt(tokenizer, prompt: str) -> dict:
    """Apply chat template and tokenize a user prompt.

    Returns dict with input_ids and attention_mask on model device.
    """
    messages = [{"role": "user", "content": prompt}]
    input_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(input_text, return_tensors="pt")
    return inputs


def find_think_end_token_id(tokenizer) -> int | None:
    """Find the token ID for '</think>' in the tokenizer vocabulary."""
    # Try encoding the exact string
    token_ids = tokenizer.encode("</think>", add_special_tokens=False)
    if len(token_ids) == 1:
        return token_ids[0]
    # Fallback: search vocab
    for token, tid in tokenizer.get_vocab().items():
        if "</think>" in token:
            return tid
    return None
