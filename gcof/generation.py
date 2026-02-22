"""Token-by-token generation with hidden state capture via forward hooks."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .config import GenerationConfig, NUM_CAPTURE_LAYERS, HIDDEN_SIZE
from .model_loader import prepare_prompt, find_think_end_token_id
from .utils import clear_gpu_memory


@dataclass
class GenerationTrace:
    """Complete trace from a single generation run."""
    token_ids: list[int]          # generated token IDs
    token_strings: list[str]      # decoded token strings
    hidden_states: torch.Tensor   # (T, NUM_CAPTURE_LAYERS, HIDDEN_SIZE) float32 CPU
    think_end_idx: int | None     # token index where </think> was generated
    prompt_text: str              # original prompt


class HiddenStateCapture:
    """Captures last-token hidden states from all layers via forward hooks.

    Hooks are placed on:
      - model.model.embed_tokens (layer index 0)
      - model.model.layers[i] for i in 0..27 (layer indices 1..28)

    Each hook captures output[:, -1, :] detached to float32 CPU.
    """

    def __init__(self, model):
        self.model = model
        self._hooks = []
        self._current_states = {}  # layer_idx -> tensor

    def install(self):
        """Register forward hooks on the model."""
        # Hook on embedding layer (index 0)
        handle = self.model.model.embed_tokens.register_forward_hook(
            self._make_hook(0)
        )
        self._hooks.append(handle)

        # Hook on each decoder layer (indices 1..28)
        for i, layer in enumerate(self.model.model.layers):
            handle = layer.register_forward_hook(self._make_hook(i + 1))
            self._hooks.append(handle)

    def _make_hook(self, layer_idx: int):
        """Create a hook function for a given layer index."""
        def hook_fn(module, input, output):
            # Embedding layer returns a tensor directly
            # Decoder layers return a tuple (hidden_states, ...)
            if isinstance(output, tuple):
                hidden = output[0]
            else:
                hidden = output
            # Capture last token, move to CPU as float32
            self._current_states[layer_idx] = (
                hidden[:, -1, :].detach().float().cpu()
            )
        return hook_fn

    def get_and_clear(self) -> torch.Tensor:
        """Retrieve captured states for the current step and clear buffer.

        Returns: tensor of shape (NUM_CAPTURE_LAYERS, HIDDEN_SIZE)
        """
        states = torch.stack(
            [self._current_states[i] for i in range(NUM_CAPTURE_LAYERS)],
            dim=0,
        ).squeeze(1)  # remove batch dim → (29, 3584)
        self._current_states.clear()
        return states

    def remove(self):
        """Remove all hooks."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._current_states.clear()


def _sample_top_p(logits: torch.Tensor, temperature: float, top_p: float) -> int:
    """Sample a token from logits with temperature and nucleus (top-p) sampling."""
    logits = logits / temperature
    probs = F.softmax(logits, dim=-1)

    # Sort probabilities descending
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

    # Remove tokens with cumulative probability above top_p
    sorted_mask = cumulative_probs - sorted_probs > top_p
    sorted_probs[sorted_mask] = 0.0
    sorted_probs /= sorted_probs.sum()

    # Sample from filtered distribution
    idx = torch.multinomial(sorted_probs, num_samples=1).item()
    return sorted_indices[idx].item()


@torch.no_grad()
def generate_with_trace(
    model,
    tokenizer,
    prompt: str,
    config: GenerationConfig | None = None,
) -> GenerationTrace:
    """Generate tokens autoregressively while capturing hidden states.

    Uses manual loop with KV-cache (NOT model.generate()) to hook into
    every forward pass and capture per-layer hidden states.

    Args:
        model: The loaded causal LM.
        tokenizer: The loaded tokenizer.
        prompt: User prompt text.
        config: Generation hyperparameters.

    Returns:
        GenerationTrace with token_ids, hidden_states (T,29,3584), etc.
    """
    if config is None:
        config = GenerationConfig()

    # Set seed for reproducibility
    if config.seed is not None:
        torch.manual_seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(config.seed)

    # Prepare input
    inputs = prepare_prompt(tokenizer, prompt)
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs["attention_mask"].to(model.device)

    # Find </think> token
    think_end_token_id = find_think_end_token_id(tokenizer)
    think_end_idx = None

    # Install hooks
    capture = HiddenStateCapture(model)
    capture.install()

    all_hidden_states = []
    generated_token_ids = []
    past_key_values = None

    try:
        # Process the full prompt first to build KV cache
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
        )
        past_key_values = outputs.past_key_values
        logits = outputs.logits[:, -1, :]

        # Capture hidden states from the prompt's last position
        step_states = capture.get_and_clear()
        all_hidden_states.append(step_states)

        # Sample first token
        token_id = _sample_top_p(
            logits.squeeze(0).float(), config.temperature, config.top_p
        )
        generated_token_ids.append(token_id)

        if token_id == think_end_token_id:
            think_end_idx = 0

        # Autoregressive loop
        for step in range(1, config.max_tokens):
            # Prepare single-token input
            next_input = torch.tensor([[token_id]], device=model.device)
            # Extend attention mask
            attention_mask = torch.cat(
                [attention_mask, torch.ones(1, 1, device=model.device)],
                dim=1,
            )

            outputs = model(
                input_ids=next_input,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = outputs.past_key_values
            logits = outputs.logits[:, -1, :]

            # Capture hidden states
            step_states = capture.get_and_clear()
            all_hidden_states.append(step_states)

            # Sample next token
            token_id = _sample_top_p(
                logits.squeeze(0).float(), config.temperature, config.top_p
            )
            generated_token_ids.append(token_id)

            # Check for </think>
            if think_end_idx is None and token_id == think_end_token_id:
                think_end_idx = step

            # Check EOS
            if token_id == tokenizer.eos_token_id:
                break

            # Progress reporting every 100 tokens
            if step % 100 == 0:
                print(f"  Generated {step} tokens...")

    finally:
        capture.remove()
        # Free KV cache
        del past_key_values
        clear_gpu_memory()

    # Stack hidden states: (T, 29, 3584)
    hidden_states = torch.stack(all_hidden_states, dim=0)

    # Decode tokens
    token_strings = [tokenizer.decode([tid]) for tid in generated_token_ids]

    T = len(generated_token_ids)
    print(f"  Generation complete: {T} tokens, "
          f"think_end at step {think_end_idx}, "
          f"hidden_states shape {tuple(hidden_states.shape)}")

    return GenerationTrace(
        token_ids=generated_token_ids,
        token_strings=token_strings,
        hidden_states=hidden_states,
        think_end_idx=think_end_idx,
        prompt_text=prompt,
    )
