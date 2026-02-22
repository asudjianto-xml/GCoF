"""Layerwise logit probing and commitment detection."""

from dataclasses import dataclass

import torch

from .config import CommitmentConfig, NUM_CAPTURE_LAYERS
from .utils import clear_gpu_memory


@dataclass
class CommitmentResult:
    """Results from commitment analysis."""
    margins: torch.Tensor           # (T, L) margin values per step per layer
    commitment_time: int | None     # t*: first step with K consecutive margins > tau
    commitment_layer: torch.Tensor  # (T,) earliest layer with margin > tau per step
    top_token_ids: torch.Tensor     # (T, L) predicted token per step per layer


@torch.no_grad()
def compute_commitment(
    model,
    hidden_states: torch.Tensor,
    token_ids: list[int],
    config: CommitmentConfig | None = None,
) -> CommitmentResult:
    """Perform layerwise logit probing and detect commitment.

    For each generation step t and layer l, applies the model's final
    RMSNorm + lm_head to get logits, then computes:
      margin = z(y*) - max_{y' != y*} z(y')
    where y* is the actually generated token.

    Processes in chunks to manage GPU memory.

    Args:
        model: The loaded causal LM.
        hidden_states: (T, L, D) float32 CPU tensor from generation.
        token_ids: List of T generated token IDs.
        config: Commitment detection hyperparameters.

    Returns:
        CommitmentResult with margins, commitment time, layer info.
    """
    if config is None:
        config = CommitmentConfig()

    T, L, D = hidden_states.shape
    device = model.device

    # Access final norm and lm_head
    final_norm = model.model.norm
    lm_head = model.lm_head

    # Output tensors (stay on CPU)
    all_margins = torch.zeros(T, L)
    all_top_tokens = torch.zeros(T, L, dtype=torch.long)

    chunk_size = config.logit_chunk_size

    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        chunk_hidden = hidden_states[start:end]  # (chunk, L, D)

        for l in range(L):
            # Move layer hidden states to GPU
            h = chunk_hidden[:, l, :].to(device, dtype=torch.bfloat16)  # (chunk, D)

            # Apply RMSNorm then lm_head
            normed = final_norm(h)
            logits = lm_head(normed).float().cpu()  # (chunk, V)

            for i, t in enumerate(range(start, end)):
                target_id = token_ids[t]
                target_logit = logits[i, target_id].item()

                # Mask out the target to find max of remaining
                logits_masked = logits[i].clone()
                logits_masked[target_id] = float("-inf")
                max_other = logits_masked.max().item()

                all_margins[t, l] = target_logit - max_other
                all_top_tokens[t, l] = logits[i].argmax().item()

            del h, normed, logits
        clear_gpu_memory()

        if start > 0 and start % (chunk_size * 5) == 0:
            print(f"    Commitment probing: {start}/{T} steps done")

    # ── Detect commitment time t* ──────────────────────────────────────
    # Use the final layer (index L-1) margins for temporal commitment
    final_layer_margins = all_margins[:, -1]  # (T,)
    commitment_time = _find_commitment_time(
        final_layer_margins, config.tau, config.K
    )

    # ── Per-step commitment layer ──────────────────────────────────────
    # Earliest layer where margin > tau for each step
    commitment_layer = torch.full((T,), L, dtype=torch.long)
    above_tau = all_margins > config.tau  # (T, L)
    for t in range(T):
        layer_indices = torch.where(above_tau[t])[0]
        if len(layer_indices) > 0:
            commitment_layer[t] = layer_indices[0].item()

    print(f"  Commitment analysis done: t*={commitment_time}, "
          f"tau={config.tau}, K={config.K}")

    return CommitmentResult(
        margins=all_margins,
        commitment_time=commitment_time,
        commitment_layer=commitment_layer,
        top_token_ids=all_top_tokens,
    )


def _find_commitment_time(
    margins: torch.Tensor, tau: float, K: int
) -> int | None:
    """Find the first step where margin exceeds tau for K consecutive steps."""
    T = margins.shape[0]
    consecutive = 0
    for t in range(T):
        if margins[t].item() > tau:
            consecutive += 1
            if consecutive >= K:
                return t - K + 1  # start of the run
        else:
            consecutive = 0
    return None
