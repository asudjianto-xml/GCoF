"""Semantic analysis: PCA subspaces, projection energies, cue dominance."""

from dataclasses import dataclass

import torch
import numpy as np
from sklearn.decomposition import PCA

from .config import SemanticConfig
from .trajectory import TrajectoryResult


@dataclass
class SemanticSubspaces:
    """PCA-based concept and cue subspaces."""
    concept_components: np.ndarray  # (n_components, D) PCA basis for concept
    cue_components: np.ndarray      # (n_components, D) PCA basis for cue
    concept_explained: np.ndarray   # explained variance ratios
    cue_explained: np.ndarray


@dataclass
class SemanticResult:
    """Projection energies and cue dominance per step."""
    energy_concept: torch.Tensor    # (T-1,) concept projection energy per step
    energy_cue: torch.Tensor        # (T-1,) cue projection energy per step
    cue_dominance: torch.Tensor     # (T-1,) cue dominance ratio R = E_Q/(E_C+E_Q)
    mean_cue_dominance: float       # scalar mean over all steps


def build_subspaces(
    concept_velocities: list[torch.Tensor],
    cue_velocities: list[torch.Tensor],
    config: SemanticConfig | None = None,
) -> SemanticSubspaces:
    """Build PCA subspaces from concept and cue velocity vectors.

    Args:
        concept_velocities: List of (T_i-1, L, D) velocity tensors from
            unambiguous "concept" prompts.
        cue_velocities: List of (T_i-1, L, D) velocity tensors from
            misleading "cue" prompts.
        config: PCA configuration.

    Returns:
        SemanticSubspaces with fitted PCA components.
    """
    if config is None:
        config = SemanticConfig()

    # Aggregate final-layer velocities across all traces
    concept_vecs = _aggregate_final_layer(concept_velocities)
    cue_vecs = _aggregate_final_layer(cue_velocities)

    n_comp = min(config.n_components, concept_vecs.shape[0], concept_vecs.shape[1])

    # Fit PCA for concept subspace
    pca_concept = PCA(n_components=n_comp)
    pca_concept.fit(concept_vecs)

    n_comp_cue = min(config.n_components, cue_vecs.shape[0], cue_vecs.shape[1])
    pca_cue = PCA(n_components=n_comp_cue)
    pca_cue.fit(cue_vecs)

    print(f"  Semantic subspaces built: concept={n_comp} components "
          f"({pca_concept.explained_variance_ratio_.sum():.2%} var), "
          f"cue={n_comp_cue} components "
          f"({pca_cue.explained_variance_ratio_.sum():.2%} var)")

    return SemanticSubspaces(
        concept_components=pca_concept.components_,
        cue_components=pca_cue.components_,
        concept_explained=pca_concept.explained_variance_ratio_,
        cue_explained=pca_cue.explained_variance_ratio_,
    )


def compute_semantic_projections(
    trajectory: TrajectoryResult,
    subspaces: SemanticSubspaces,
) -> SemanticResult:
    """Compute projection energies and cue dominance for a single trace.

    For each velocity step v_t (final layer):
      E_C(t) = ||P_C v_t||² / ||v_t||²
      E_Q(t) = ||P_Q v_t||² / ||v_t||²
      R(t) = E_Q(t) / (E_C(t) + E_Q(t))

    Args:
        trajectory: TrajectoryResult for one generation trace.
        subspaces: SemanticSubspaces built from reference traces.

    Returns:
        SemanticResult with per-step projection energies and cue dominance.
    """
    # Use final layer velocities
    v = trajectory.velocity[:, -1, :]  # (T-1, D)
    v_np = v.numpy()

    # Projection matrices: P = V^T V where V is (n_components, D)
    C = subspaces.concept_components  # (n_c, D)
    Q = subspaces.cue_components      # (n_q, D)

    # Project: P_C v = C^T (C v^T) → compute as (v @ C^T) then norm
    proj_concept = v_np @ C.T  # (T-1, n_c)
    proj_cue = v_np @ Q.T      # (T-1, n_q)

    # Energies: ||projection||² / ||v||²
    v_norm_sq = np.sum(v_np**2, axis=1, keepdims=False)  # (T-1,)
    v_norm_sq = np.maximum(v_norm_sq, 1e-10)  # avoid division by zero

    energy_concept = np.sum(proj_concept**2, axis=1) / v_norm_sq  # (T-1,)
    energy_cue = np.sum(proj_cue**2, axis=1) / v_norm_sq          # (T-1,)

    # Cue dominance ratio
    total_energy = energy_concept + energy_cue
    total_energy = np.maximum(total_energy, 1e-10)
    cue_dominance = energy_cue / total_energy  # (T-1,)

    mean_dom = float(np.mean(cue_dominance))

    return SemanticResult(
        energy_concept=torch.from_numpy(energy_concept).float(),
        energy_cue=torch.from_numpy(energy_cue).float(),
        cue_dominance=torch.from_numpy(cue_dominance).float(),
        mean_cue_dominance=mean_dom,
    )


def _aggregate_final_layer(velocity_list: list[torch.Tensor]) -> np.ndarray:
    """Concatenate final-layer velocity vectors across multiple traces.

    Args:
        velocity_list: List of (T_i-1, L, D) velocity tensors.

    Returns:
        (N, D) numpy array of aggregated final-layer velocities.
    """
    vecs = []
    for v in velocity_list:
        # v is (T-1, L, D); take final layer
        vecs.append(v[:, -1, :].numpy())
    return np.concatenate(vecs, axis=0)
