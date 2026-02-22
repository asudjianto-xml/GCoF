"""Visualization: 6 plot types for GCoF analysis."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import torch

from .trajectory import TrajectoryResult
from .commitment import CommitmentResult
from .semantic import SemanticResult
from .gcof_score import GCOFScore


def _save(fig, path: Path, name: str):
    """Save figure and close."""
    fpath = path / f"{name}.png"
    fig.savefig(fpath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fpath}")


def plot_commitment_timeline(
    commitment: CommitmentResult,
    think_end_idx: int | None,
    tau: float,
    task_name: str,
    out_dir: Path,
):
    """Plot 1: Margin vs token step for the final layer.

    Shows tau threshold, think boundary, and commitment marker.
    """
    margins = commitment.margins[:, -1].numpy()  # final layer
    T = len(margins)
    steps = np.arange(T)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(steps, margins, linewidth=0.8, color="steelblue", label="Margin (final layer)")
    ax.axhline(y=tau, color="red", linestyle="--", linewidth=1, label=f"τ = {tau}")

    if think_end_idx is not None:
        ax.axvline(x=think_end_idx, color="green", linestyle="-.", linewidth=1.5,
                    label=f"</think> @ step {think_end_idx}")

    if commitment.commitment_time is not None:
        ax.axvline(x=commitment.commitment_time, color="orange", linestyle=":",
                    linewidth=2, label=f"t* = {commitment.commitment_time}")

    ax.set_xlabel("Token Step")
    ax.set_ylabel("Margin (logit gap)")
    ax.set_title(f"Commitment Timeline — {task_name}")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)
    _save(fig, out_dir, "commitment_timeline")


def plot_layerwise_heatmap(
    commitment: CommitmentResult,
    think_end_idx: int | None,
    tau: float,
    task_name: str,
    out_dir: Path,
):
    """Plot 2: Layer × token heatmap of margins with contour at tau."""
    margins = commitment.margins.numpy()  # (T, L)
    T, L = margins.shape

    fig, ax = plt.subplots(figsize=(14, 8))

    # Transpose so layers are on Y-axis
    data = margins.T  # (L, T)

    # Use symmetric colormap centered at tau
    vmax = max(abs(data.min()), abs(data.max()), tau * 3)
    im = ax.imshow(
        data, aspect="auto", cmap="RdBu_r",
        norm=mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax),
        origin="lower", interpolation="nearest",
    )
    fig.colorbar(im, ax=ax, label="Margin")

    # Contour at tau
    ax.contour(data, levels=[tau], colors="black", linewidths=1.5, linestyles="--")

    if think_end_idx is not None:
        ax.axvline(x=think_end_idx, color="lime", linestyle="-.", linewidth=1.5)

    if commitment.commitment_time is not None:
        ax.axvline(x=commitment.commitment_time, color="orange", linestyle=":",
                    linewidth=2)

    # Label layers
    layer_labels = ["emb"] + [str(i) for i in range(L - 1)]
    tick_positions = list(range(0, L, max(1, L // 10)))
    ax.set_yticks(tick_positions)
    ax.set_yticklabels([layer_labels[i] for i in tick_positions])

    ax.set_xlabel("Token Step")
    ax.set_ylabel("Layer")
    ax.set_title(f"Layerwise Margin Heatmap — {task_name}")
    _save(fig, out_dir, "layerwise_heatmap")


def plot_curvature_profile(
    trajectory: TrajectoryResult,
    commitment_time: int | None,
    think_end_idx: int | None,
    task_name: str,
    out_dir: Path,
):
    """Plot 3: Curvature κ_t across selected layers."""
    curvature = trajectory.curvature.numpy()  # (T-2, L)
    T_curv, L = curvature.shape
    steps = np.arange(T_curv)

    fig, ax = plt.subplots(figsize=(14, 5))

    # Plot a few representative layers
    layers_to_plot = [0, L // 4, L // 2, 3 * L // 4, L - 1]
    layer_labels = ["emb"] + [str(i) for i in range(L - 1)]
    colors = plt.cm.viridis(np.linspace(0, 1, len(layers_to_plot)))

    for idx, l in enumerate(layers_to_plot):
        ax.plot(steps, curvature[:, l], linewidth=0.8, color=colors[idx],
                label=f"Layer {layer_labels[l]}", alpha=0.8)

    if think_end_idx is not None and think_end_idx - 2 < T_curv:
        ax.axvline(x=max(0, think_end_idx - 2), color="green", linestyle="-.",
                    linewidth=1.5, label="</think>")

    if commitment_time is not None and commitment_time - 2 < T_curv:
        ax.axvline(x=max(0, commitment_time - 2), color="orange", linestyle=":",
                    linewidth=2, label=f"t* = {commitment_time}")

    ax.set_xlabel("Token Step")
    ax.set_ylabel("Curvature κ_t")
    ax.set_title(f"Curvature Profile — {task_name}")
    ax.legend(loc="upper right", fontsize=7)
    ax.grid(True, alpha=0.3)
    _save(fig, out_dir, "curvature_profile")


def plot_velocity_norms(
    trajectory: TrajectoryResult,
    commitment_time: int | None,
    think_end_idx: int | None,
    task_name: str,
    out_dir: Path,
):
    """Plot 4: ||v_t|| trajectory per selected layer."""
    vel_norms = trajectory.velocity_norms.numpy()  # (T-1, L)
    T_vel, L = vel_norms.shape
    steps = np.arange(T_vel)

    fig, ax = plt.subplots(figsize=(14, 5))

    layers_to_plot = [0, L // 4, L // 2, 3 * L // 4, L - 1]
    layer_labels = ["emb"] + [str(i) for i in range(L - 1)]
    colors = plt.cm.plasma(np.linspace(0, 1, len(layers_to_plot)))

    for idx, l in enumerate(layers_to_plot):
        ax.plot(steps, vel_norms[:, l], linewidth=0.8, color=colors[idx],
                label=f"Layer {layer_labels[l]}", alpha=0.8)

    if think_end_idx is not None and think_end_idx - 1 < T_vel:
        ax.axvline(x=max(0, think_end_idx - 1), color="green", linestyle="-.",
                    linewidth=1.5, label="</think>")

    if commitment_time is not None and commitment_time - 1 < T_vel:
        ax.axvline(x=max(0, commitment_time - 1), color="orange", linestyle=":",
                    linewidth=2, label=f"t* = {commitment_time}")

    ax.set_xlabel("Token Step")
    ax.set_ylabel("||v_t|| (velocity norm)")
    ax.set_title(f"Velocity Norms — {task_name}")
    ax.legend(loc="upper right", fontsize=7)
    ax.grid(True, alpha=0.3)
    _save(fig, out_dir, "velocity_norms")


def plot_semantic_projection(
    semantic: SemanticResult,
    think_end_idx: int | None,
    commitment_time: int | None,
    task_name: str,
    out_dir: Path,
):
    """Plot 5: E_C vs E_Q energies and cue dominance ratio."""
    e_c = semantic.energy_concept.numpy()
    e_q = semantic.energy_cue.numpy()
    dom = semantic.cue_dominance.numpy()
    T = len(e_c)
    steps = np.arange(T)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # Top: projection energies
    ax1.plot(steps, e_c, linewidth=1, color="blue", label="E_concept", alpha=0.8)
    ax1.plot(steps, e_q, linewidth=1, color="red", label="E_cue", alpha=0.8)
    ax1.set_ylabel("Projection Energy")
    ax1.set_title(f"Semantic Projections — {task_name}")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Bottom: cue dominance ratio
    ax2.plot(steps, dom, linewidth=1, color="purple", label="Cue Dominance R")
    ax2.axhline(y=0.5, color="gray", linestyle="--", linewidth=0.8, label="R = 0.5")
    ax2.set_xlabel("Token Step")
    ax2.set_ylabel("Cue Dominance Ratio")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    for ax in (ax1, ax2):
        if think_end_idx is not None and think_end_idx - 1 < T:
            ax.axvline(x=max(0, think_end_idx - 1), color="green",
                        linestyle="-.", linewidth=1.5)
        if commitment_time is not None and commitment_time - 1 < T:
            ax.axvline(x=max(0, commitment_time - 1), color="orange",
                        linestyle=":", linewidth=2)

    _save(fig, out_dir, "semantic_projection")


def plot_gcof_comparison(
    scores: dict[str, GCOFScore],
    out_dir: Path,
):
    """Plot 6: Bar chart comparing GCoF scores across tasks."""
    task_names = list(scores.keys())
    n = len(task_names)

    gcof_vals = [s.score for s in scores.values()]
    s_commit_vals = [s.s_commit for s in scores.values()]
    s_cue_vals = [s.s_cue for s in scores.values()]
    s_smooth_vals = [s.s_smooth for s in scores.values()]

    x = np.arange(n)
    width = 0.2

    fig, ax = plt.subplots(figsize=(max(10, n * 1.5), 6))
    ax.bar(x - 1.5 * width, gcof_vals, width, label="GCoF (total)", color="steelblue")
    ax.bar(x - 0.5 * width, s_commit_vals, width, label="S_commit", color="orange")
    ax.bar(x + 0.5 * width, s_cue_vals, width, label="S_cue", color="red")
    ax.bar(x + 1.5 * width, s_smooth_vals, width, label="S_smooth", color="green")

    ax.set_xticks(x)
    ax.set_xticklabels(task_names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Score")
    ax.set_title("GCoF Score Comparison Across Tasks")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim(0, 1.05)
    _save(fig, out_dir, "gcof_comparison")
