#!/usr/bin/env python3
"""GCoF: Geometric Chain-of-Fit Detection — Main experiment runner.

Usage:
    python run_gcof.py                           # Run all tasks
    python run_gcof.py --tasks arithmetic        # Single category
    python run_gcof.py --tasks arithmetic counterfactual  # Multiple
    python run_gcof.py --tau 3.0 --K 3           # Custom thresholds
    python run_gcof.py --max-tokens 512          # Limit generation
    python run_gcof.py --skip-semantic            # Skip PCA analysis
"""

import argparse
import sys
from pathlib import Path

import torch

from gcof.config import GCOFConfig, GenerationConfig, CommitmentConfig, RESULTS_DIR
from gcof.model_loader import load_model_and_tokenizer
from gcof.generation import generate_with_trace, GenerationTrace
from gcof.trajectory import compute_trajectory, TrajectoryResult
from gcof.commitment import compute_commitment, CommitmentResult
from gcof.semantic import build_subspaces, compute_semantic_projections, SemanticResult
from gcof.gcof_score import compute_gcof_score, GCOFScore
from gcof.experiments import get_tasks, Task, TASK_CATEGORIES
from gcof.visualize import (
    plot_commitment_timeline,
    plot_layerwise_heatmap,
    plot_curvature_profile,
    plot_velocity_norms,
    plot_semantic_projection,
    plot_gcof_comparison,
)
from gcof.utils import timer, save_json, clear_gpu_memory, gpu_memory_mb


def run_single_task(
    model,
    tokenizer,
    task: Task,
    gen_config: GenerationConfig,
    commit_config: CommitmentConfig,
    gcof_config: GCOFConfig,
    out_dir: Path,
    semantic_result: SemanticResult | None = None,
) -> dict:
    """Run the full GCoF pipeline for a single task.

    Returns a dict summary for JSON export.
    """
    print(f"\n{'='*60}")
    print(f"Task: {task.name} ({task.category})")
    print(f"Prompt: {task.prompt}")
    print(f"{'='*60}")

    task_dir = out_dir / task.category / task.name
    task_dir.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Generate with trace ────────────────────────────────────
    print("\n[1/4] Generating with hidden state capture...")
    with timer("Generation"):
        trace = generate_with_trace(model, tokenizer, task.prompt, gen_config)

    # Save generated text
    full_text = "".join(trace.token_strings)
    (task_dir / "generated_text.txt").write_text(full_text)

    # ── Step 2: Trajectory geometry ────────────────────────────────────
    print("\n[2/4] Computing trajectory geometry...")
    with timer("Trajectory"):
        traj = compute_trajectory(trace.hidden_states)

    # ── Step 3: Commitment analysis ────────────────────────────────────
    print("\n[3/4] Computing layerwise commitment...")
    with timer("Commitment"):
        commit = compute_commitment(
            model, trace.hidden_states, trace.token_ids, commit_config
        )

    # ── Step 4: GCoF score ─────────────────────────────────────────────
    print("\n[4/4] Computing GCoF score...")
    cue_dom = semantic_result.mean_cue_dominance if semantic_result else None
    gcof = compute_gcof_score(
        traj, commit, trace.think_end_idx,
        len(trace.token_ids), cue_dom, gcof_config,
    )

    # ── Plots ──────────────────────────────────────────────────────────
    print("\nGenerating plots...")
    tau = commit_config.tau

    plot_commitment_timeline(commit, trace.think_end_idx, tau, task.name, task_dir)
    plot_layerwise_heatmap(commit, trace.think_end_idx, tau, task.name, task_dir)
    plot_curvature_profile(traj, commit.commitment_time, trace.think_end_idx,
                           task.name, task_dir)
    plot_velocity_norms(traj, commit.commitment_time, trace.think_end_idx,
                        task.name, task_dir)

    if semantic_result is not None:
        plot_semantic_projection(semantic_result, trace.think_end_idx,
                                  commit.commitment_time, task.name, task_dir)

    # ── Summary ────────────────────────────────────────────────────────
    summary = {
        "task_name": task.name,
        "category": task.category,
        "prompt": task.prompt,
        "description": task.description,
        "num_tokens": len(trace.token_ids),
        "think_end_idx": trace.think_end_idx,
        "commitment_time": gcof.commitment_time,
        "gcof_score": gcof.score,
        "s_commit": gcof.s_commit,
        "s_cue": gcof.s_cue,
        "s_smooth": gcof.s_smooth,
        "curvature_ratio": gcof.curvature_ratio,
        "generated_text_preview": full_text[:500],
    }

    save_json(summary, task_dir / "task_summary.json")

    print(f"\nGCoF Score: {gcof.score:.4f} "
          f"(commit={gcof.s_commit:.3f}, cue={gcof.s_cue:.3f}, "
          f"smooth={gcof.s_smooth:.3f})")
    print(f"Commitment time: {gcof.commitment_time}, "
          f"Think boundary: {trace.think_end_idx}")

    # Free memory
    del trace, traj
    clear_gpu_memory()

    return summary, commit, gcof


def run_semantic_analysis(
    model, tokenizer, gen_config, tasks, all_traces_data
):
    """Build semantic subspaces and compute projections.

    Uses arithmetic tasks as "concept" (unambiguous computation)
    and counterfactual tasks as "cue" (misleading surface patterns).
    """
    print(f"\n{'='*60}")
    print("Building semantic subspaces...")
    print(f"{'='*60}")

    # Collect velocity vectors by category
    concept_velocities = []
    cue_velocities = []

    for task_name, data in all_traces_data.items():
        category = data["category"]
        velocity = data["velocity"]
        if category in ("arithmetic", "distance"):
            concept_velocities.append(velocity)
        elif category in ("counterfactual", "forced"):
            cue_velocities.append(velocity)

    if not concept_velocities or not cue_velocities:
        print("  Skipping semantic analysis: need both concept and cue traces")
        return {}

    subspaces = build_subspaces(concept_velocities, cue_velocities)

    # Compute projections for each trace
    semantic_results = {}
    for task_name, data in all_traces_data.items():
        traj = data["trajectory"]
        sem = compute_semantic_projections(traj, subspaces)
        semantic_results[task_name] = sem
        print(f"  {task_name}: mean cue dominance = {sem.mean_cue_dominance:.4f}")

    return semantic_results


def main():
    parser = argparse.ArgumentParser(
        description="GCoF: Geometric Chain-of-Fit Detection"
    )
    parser.add_argument(
        "--tasks", nargs="*", default=None,
        help=f"Task categories to run. Options: {list(TASK_CATEGORIES.keys())}. "
             "Default: all.",
    )
    parser.add_argument("--tau", type=float, default=2.0,
                        help="Margin threshold for commitment (default: 2.0)")
    parser.add_argument("--K", type=int, default=5,
                        help="Consecutive steps for commitment (default: 5)")
    parser.add_argument("--max-tokens", type=int, default=2048,
                        help="Maximum tokens to generate (default: 2048)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--skip-semantic", action="store_true",
                        help="Skip PCA-based semantic analysis")
    parser.add_argument("--output-dir", type=str, default=str(RESULTS_DIR),
                        help="Output directory for results")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build configs
    gen_config = GenerationConfig(
        temperature=0.6, top_p=0.95,
        max_tokens=args.max_tokens, seed=args.seed,
    )
    commit_config = CommitmentConfig(tau=args.tau, K=args.K)
    gcof_config = GCOFConfig(commitment=commit_config)

    # Get tasks
    tasks = get_tasks(args.tasks)
    print(f"Running {len(tasks)} tasks across categories: "
          f"{sorted(set(t.category for t in tasks))}")
    print(f"Config: tau={args.tau}, K={args.K}, max_tokens={args.max_tokens}")

    # ── Load model ─────────────────────────────────────────────────────
    print(f"\nGPU memory before model load: {gpu_memory_mb():.0f} MB")
    with timer("Model loading"):
        model, tokenizer = load_model_and_tokenizer()
    print(f"GPU memory after model load: {gpu_memory_mb():.0f} MB")

    # ── Phase 1: Run all tasks (generation + trajectory + commitment) ──
    all_scores = {}
    all_traces_data = {}  # for semantic analysis

    for task in tasks:
        # First pass: generate + analyze without semantic
        summary, commit, gcof = run_single_task(
            model, tokenizer, task, gen_config, commit_config, gcof_config,
            out_dir, semantic_result=None,
        )
        all_scores[task.name] = gcof

        # If we need semantic analysis, re-run generation to get velocities
        # Actually, let's capture what we need in the first pass
        # We need to re-generate to get trajectories for PCA
        # This is expensive, so we'll do a second pass only for semantic

    # ── Phase 2: Semantic analysis (optional) ──────────────────────────
    if not args.skip_semantic and len(tasks) >= 2:
        print("\n\nRunning second pass for semantic analysis...")
        for task in tasks:
            print(f"\n  Re-generating trace for {task.name}...")
            trace = generate_with_trace(model, tokenizer, task.prompt, gen_config)
            traj = compute_trajectory(trace.hidden_states)
            all_traces_data[task.name] = {
                "category": task.category,
                "velocity": traj.velocity,
                "trajectory": traj,
                "trace": trace,
            }
            del trace
            clear_gpu_memory()

        semantic_results = run_semantic_analysis(
            model, tokenizer, gen_config, tasks, all_traces_data
        )

        # Recompute GCoF scores with semantic info
        if semantic_results:
            for task in tasks:
                if task.name in semantic_results:
                    sem = semantic_results[task.name]
                    traj = all_traces_data[task.name]["trajectory"]
                    trace = all_traces_data[task.name]["trace"]

                    # Re-run commitment for the second trace
                    commit = compute_commitment(
                        model, trace.hidden_states, trace.token_ids, commit_config
                    )

                    gcof = compute_gcof_score(
                        traj, commit, trace.think_end_idx,
                        len(trace.token_ids), sem.mean_cue_dominance, gcof_config,
                    )
                    all_scores[task.name] = gcof

                    # Plot semantic projection
                    task_dir = out_dir / task.category / task.name
                    plot_semantic_projection(
                        sem, trace.think_end_idx, commit.commitment_time,
                        task.name, task_dir,
                    )

        # Cleanup
        del all_traces_data
        clear_gpu_memory()

    # ── Phase 3: Comparison plots + summary ────────────────────────────
    print(f"\n{'='*60}")
    print("Generating comparison plots and summary...")
    print(f"{'='*60}")

    if all_scores:
        plot_gcof_comparison(all_scores, out_dir)

    # Build full summary
    full_summary = {
        "config": {
            "tau": args.tau,
            "K": args.K,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
            "skip_semantic": args.skip_semantic,
        },
        "results": {},
    }

    for name, gcof in all_scores.items():
        full_summary["results"][name] = {
            "gcof_score": gcof.score,
            "s_commit": gcof.s_commit,
            "s_cue": gcof.s_cue,
            "s_smooth": gcof.s_smooth,
            "commitment_time": gcof.commitment_time,
            "think_end_idx": gcof.think_end_idx,
            "curvature_ratio": gcof.curvature_ratio,
        }

    save_json(full_summary, out_dir / "gcof_summary.json")

    # ── Print summary table ────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("GCoF Results Summary")
    print(f"{'='*60}")
    print(f"{'Task':<30} {'GCoF':>6} {'Commit':>7} {'Cue':>5} {'Smooth':>7} "
          f"{'t*':>5} {'</think>':>8}")
    print("-" * 75)
    for name, gcof in all_scores.items():
        t_star = str(gcof.commitment_time) if gcof.commitment_time is not None else "N/A"
        t_think = str(gcof.think_end_idx) if gcof.think_end_idx is not None else "N/A"
        print(f"{name:<30} {gcof.score:>6.3f} {gcof.s_commit:>7.3f} "
              f"{gcof.s_cue:>5.3f} {gcof.s_smooth:>7.3f} "
              f"{t_star:>5} {t_think:>8}")

    print(f"\nResults saved to: {out_dir}")
    print("Done!")


if __name__ == "__main__":
    main()
