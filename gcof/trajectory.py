"""Trajectory geometry: velocity, curvature, bivector norms."""

from dataclasses import dataclass

import torch


@dataclass
class TrajectoryResult:
    """Geometric quantities computed from hidden state trajectories."""
    velocity: torch.Tensor         # (T-1, L, D) velocity vectors
    velocity_norms: torch.Tensor   # (T-1, L) velocity magnitudes
    curvature: torch.Tensor        # (T-2, L) curvature (change in velocity)
    bivector_norms: torch.Tensor   # (T-2, L) bivector Frobenius norms


def compute_trajectory(hidden_states: torch.Tensor) -> TrajectoryResult:
    """Compute trajectory geometry from hidden states.

    Args:
        hidden_states: (T, L, D) tensor from GenerationTrace

    Returns:
        TrajectoryResult with velocity, curvature, and bivector norms.
    """
    # Velocity: v_t = h_t - h_{t-1}
    velocity = hidden_states[1:] - hidden_states[:-1]  # (T-1, L, D)

    # Velocity norms: ||v_t||
    velocity_norms = torch.norm(velocity, dim=-1)  # (T-1, L)

    # Curvature: κ_t = ||v_t - v_{t-1}||
    curvature = torch.norm(velocity[1:] - velocity[:-1], dim=-1)  # (T-2, L)

    # Bivector Frobenius norm via identity (avoids O(d²) outer product):
    # ||B_t||_F² = 2(||v_t||²||v_{t-1}||² - (v_t·v_{t-1})²)
    v_curr = velocity[1:]   # (T-2, L, D)
    v_prev = velocity[:-1]  # (T-2, L, D)

    norm_curr_sq = (v_curr * v_curr).sum(dim=-1)  # (T-2, L)
    norm_prev_sq = (v_prev * v_prev).sum(dim=-1)  # (T-2, L)
    dot_product = (v_curr * v_prev).sum(dim=-1)    # (T-2, L)

    bivector_sq = 2.0 * (norm_curr_sq * norm_prev_sq - dot_product**2)
    # Clamp to avoid sqrt of negative due to numerical error
    bivector_norms = torch.sqrt(torch.clamp(bivector_sq, min=0.0))  # (T-2, L)

    return TrajectoryResult(
        velocity=velocity,
        velocity_norms=velocity_norms,
        curvature=curvature,
        bivector_norms=bivector_norms,
    )
