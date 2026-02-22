"""Combined GCoF score computation."""

from dataclasses import dataclass

import torch

from .config import GCOFConfig
from .trajectory import TrajectoryResult
from .commitment import CommitmentResult


@dataclass
class GCOFScore:
    """Computed GCoF score and its components."""
    score: float            # combined GCoF score
    s_commit: float         # commitment earliness sub-score
    s_cue: float            # cue dominance sub-score (0 if semantic skipped)
    s_smooth: float         # post-commitment smoothness sub-score
    commitment_time: int | None
    think_end_idx: int | None
    curvature_ratio: float  # post/pre curvature ratio


def compute_gcof_score(
    trajectory: TrajectoryResult,
    commitment: CommitmentResult,
    think_end_idx: int | None,
    T: int,
    cue_dominance: float | None = None,
    config: GCOFConfig | None = None,
) -> GCOFScore:
    """Compute the combined GCoF score.

    GCoF = w1*S_commit + w2*S_cue + w3*S_smooth

    S_commit: How early commitment occurs relative to </think>.
        = 1 - (t* / think_end_idx) if both exist, else heuristic.
    S_cue: Mean cue dominance ratio from semantic analysis.
    S_smooth: Curvature drop after commitment.
        = 1 - clamp(mean_post_curv / mean_pre_curv, 0, 1)

    Args:
        trajectory: TrajectoryResult from compute_trajectory.
        commitment: CommitmentResult from compute_commitment.
        think_end_idx: Token index where </think> was generated.
        T: Total number of generated tokens.
        cue_dominance: Mean cue dominance ratio (from semantic analysis).
        config: GCOFConfig with score weights.
    """
    if config is None:
        config = GCOFConfig()

    t_star = commitment.commitment_time

    # ── S_commit: commitment earliness ─────────────────────────────────
    if t_star is not None and think_end_idx is not None and think_end_idx > 0:
        s_commit = max(0.0, 1.0 - (t_star / think_end_idx))
    elif t_star is not None:
        # No think boundary found; normalize against total length
        s_commit = max(0.0, 1.0 - (t_star / T))
    else:
        # No commitment detected
        s_commit = 0.0

    # ── S_cue: cue dominance ───────────────────────────────────────────
    s_cue = cue_dominance if cue_dominance is not None else 0.0

    # ── S_smooth: curvature drop after commitment ──────────────────────
    curvature_ratio = _compute_curvature_ratio(
        trajectory.curvature, t_star, T
    )
    s_smooth = max(0.0, 1.0 - curvature_ratio)

    # ── Combined score ─────────────────────────────────────────────────
    score = (
        config.w_commit * s_commit
        + config.w_cue * s_cue
        + config.w_smooth * s_smooth
    )

    return GCOFScore(
        score=score,
        s_commit=s_commit,
        s_cue=s_cue,
        s_smooth=s_smooth,
        commitment_time=t_star,
        think_end_idx=think_end_idx,
        curvature_ratio=curvature_ratio,
    )


def _compute_curvature_ratio(
    curvature: torch.Tensor, t_star: int | None, T: int
) -> float:
    """Compute post/pre commitment curvature ratio.

    Uses the final layer's curvature. Returns ratio in [0, inf).
    If no commitment, returns 1.0 (neutral).
    """
    if t_star is None or curvature.shape[0] < 2:
        return 1.0

    # Curvature is (T-2, L); use final layer
    curv = curvature[:, -1]  # (T-2,)

    # Curvature index t corresponds to velocity change at step t+1
    # Pre-commitment: steps before t_star
    # Post-commitment: steps after t_star
    pre_idx = max(0, t_star - 1)  # curvature indices are offset by 1
    post_idx = min(pre_idx + 1, curv.shape[0])

    if pre_idx <= 0:
        return 1.0

    pre_mean = curv[:pre_idx].mean().item()
    post_mean = curv[post_idx:].mean().item() if post_idx < curv.shape[0] else 0.0

    if pre_mean < 1e-8:
        return 0.0

    return post_mean / pre_mean
