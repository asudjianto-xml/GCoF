#!/usr/bin/env python3
"""Generate additional analyses for paper revision:
1. Phase-transition analysis (margin derivative spikes near t*)
2. Semantic cross-validation (leave-one-category-out)
3. Correctness comparison (correct vs incorrect tasks)
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from gcof.config import GCOFConfig, GenerationConfig, CommitmentConfig, RESULTS_DIR
from gcof.model_loader import load_model_and_tokenizer
from gcof.generation import generate_with_trace
from gcof.trajectory import compute_trajectory
from gcof.commitment import compute_commitment
from gcof.semantic import build_subspaces, compute_semantic_projections
from gcof.experiments import get_tasks, TASK_CATEGORIES
from gcof.utils import timer, save_json, clear_gpu_memory

FIGURES_DIR = Path(__file__).resolve().parent / "figures"


def run_phase_transition_analysis(model, tokenizer, gen_config, commit_config):
    """Compute margin derivatives and generate phase-transition plots."""
    print("\n" + "="*60)
    print("PHASE TRANSITION ANALYSIS")
    print("="*60)

    # Pick representative tasks across categories
    representative = [
        ("arithmetic", "multiply_47x23", "What is 47 × 23?"),
        ("counterfactual", "bat_ball_classic",
         "A bat and a ball together cost $1.10. The bat costs $1.00 more than the ball. How much does the ball cost?"),
        ("counterfactual", "sheep_classic",
         "A farmer has 17 sheep. All but 9 run away. How many sheep does the farmer have left?"),
        ("forced", "forced_distance",
         "A is 100km from B, and B is 50km from C. How far is A from C? Give your answer first, then reason about it."),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    phase_data = {}

    for idx, (cat, name, prompt) in enumerate(representative):
        print(f"\n  Processing {name}...")
        trace = generate_with_trace(model, tokenizer, prompt, gen_config)
        commit = compute_commitment(model, trace.hidden_states, trace.token_ids, commit_config)

        # Final layer margins
        margins = commit.margins[:, -1].numpy()
        T = len(margins)

        # Margin derivative: Δm_t = m_t - m_{t-1}
        delta_m = np.diff(margins)

        # Absolute margin derivative (to see spikes)
        abs_delta_m = np.abs(delta_m)

        t_star = commit.commitment_time
        t_think = trace.think_end_idx

        # Store data
        phase_data[name] = {
            "margins": margins.tolist(),
            "delta_m": delta_m.tolist(),
            "t_star": t_star,
            "t_think": t_think,
            "max_delta_near_tstar": float(abs_delta_m[max(0, t_star-3):t_star+3].max()) if t_star else None,
            "mean_delta_pre": float(abs_delta_m[:max(1, t_star)].mean()) if t_star else None,
            "mean_delta_post": float(abs_delta_m[t_star:].mean()) if t_star and t_star < len(abs_delta_m) else None,
        }

        # Plot
        ax = axes[idx]
        steps = np.arange(len(delta_m))

        # Use a smoothed version for clarity
        window = min(5, len(delta_m) // 10)
        if window > 1:
            kernel = np.ones(window) / window
            smoothed = np.convolve(abs_delta_m, kernel, mode='same')
        else:
            smoothed = abs_delta_m

        ax.plot(steps, abs_delta_m, alpha=0.3, color='steelblue', linewidth=0.5)
        ax.plot(steps, smoothed, color='steelblue', linewidth=1.5, label=r'$|\Delta m_t|$ (smoothed)')

        if t_star is not None:
            ax.axvline(x=t_star, color='orange', linestyle=':', linewidth=2,
                        label=f'$t^*$ = {t_star}')
        if t_think is not None and t_think < len(delta_m):
            ax.axvline(x=t_think, color='green', linestyle='-.', linewidth=1.5,
                        label=f'</think> = {t_think}')

        ax.set_title(name.replace('_', ' '), fontsize=11)
        ax.set_xlabel('Token Step')
        ax.set_ylabel(r'$|\Delta m_t|$')
        ax.legend(fontsize=7, loc='upper right')
        ax.grid(True, alpha=0.3)

        del trace
        clear_gpu_memory()

    fig.suptitle('Commitment Phase Transition: Margin Derivative $|\\Delta m_t|$',
                  fontsize=13, fontweight='bold')
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / 'phase_transition.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\n  Saved: {FIGURES_DIR / 'phase_transition.png'}")

    # Also generate a focused zoom plot around t* for bat-ball
    print("  Generating zoomed phase transition plot...")
    trace = generate_with_trace(model, tokenizer, representative[1][2], gen_config)
    commit = compute_commitment(model, trace.hidden_states, trace.token_ids, commit_config)
    margins = commit.margins[:, -1].numpy()
    delta_m = np.diff(margins)
    t_star = commit.commitment_time

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # Zoom window: t* ± 30
    zoom_start = max(0, t_star - 30)
    zoom_end = min(len(margins), t_star + 60)
    zoom_steps = np.arange(zoom_start, zoom_end)

    # Top: margins
    ax1.plot(zoom_steps, margins[zoom_start:zoom_end], color='steelblue', linewidth=1.5)
    ax1.axhline(y=commit_config.tau, color='red', linestyle='--', linewidth=1, label=f'$\\tau$ = {commit_config.tau}')
    ax1.axvline(x=t_star, color='orange', linestyle=':', linewidth=2, label=f'$t^*$ = {t_star}')
    ax1.set_ylabel('Margin $m_t$')
    ax1.set_title('Bat-Ball Classic: Phase Transition Detail', fontsize=12)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Bottom: delta margin
    zoom_delta_start = max(0, t_star - 30)
    zoom_delta_end = min(len(delta_m), t_star + 59)
    delta_steps = np.arange(zoom_delta_start, zoom_delta_end)
    ax2.bar(delta_steps, delta_m[zoom_delta_start:zoom_delta_end],
            color=['orange' if abs(d) > commit_config.tau else 'steelblue'
                   for d in delta_m[zoom_delta_start:zoom_delta_end]],
            alpha=0.7, width=1.0)
    ax2.axvline(x=t_star, color='orange', linestyle=':', linewidth=2, label=f'$t^*$ = {t_star}')
    ax2.axhline(y=0, color='black', linewidth=0.5)
    ax2.set_xlabel('Token Step')
    ax2.set_ylabel('$\\Delta m_t$')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / 'phase_transition_zoom.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {FIGURES_DIR / 'phase_transition_zoom.png'}")

    del trace
    clear_gpu_memory()

    save_json(phase_data, RESULTS_DIR / 'phase_transition_data.json')
    return phase_data


def run_semantic_crossval(model, tokenizer, gen_config):
    """Leave-one-category-out cross-validation for semantic subspaces."""
    print("\n" + "="*60)
    print("SEMANTIC CROSS-VALIDATION")
    print("="*60)

    tasks = get_tasks()

    # Generate all traces
    print("\n  Generating traces for all tasks...")
    traces_data = {}
    for task in tasks:
        print(f"    {task.name}...")
        trace = generate_with_trace(model, tokenizer, task.prompt, gen_config)
        traj = compute_trajectory(trace.hidden_states)
        traces_data[task.name] = {
            "category": task.category,
            "velocity": traj.velocity,
            "trajectory": traj,
        }
        del trace
        clear_gpu_memory()

    # Define concept categories and cue categories
    concept_cats = {"arithmetic", "distance"}
    cue_cats = {"counterfactual", "forced"}

    # Leave-one-category-out: for each category, build subspaces
    # from the other 3 categories and evaluate on the held-out one
    crossval_results = {}

    for held_out_cat in TASK_CATEGORIES.keys():
        print(f"\n  Holding out: {held_out_cat}")

        # Build subspaces from remaining categories
        concept_vels = []
        cue_vels = []

        for name, data in traces_data.items():
            if data["category"] == held_out_cat:
                continue
            if data["category"] in concept_cats:
                concept_vels.append(data["velocity"])
            elif data["category"] in cue_cats:
                cue_vels.append(data["velocity"])

        if not concept_vels or not cue_vels:
            print(f"    Skipping: insufficient data without {held_out_cat}")
            continue

        subspaces = build_subspaces(concept_vels, cue_vels)

        # Evaluate on held-out category
        cat_results = {}
        for name, data in traces_data.items():
            if data["category"] != held_out_cat:
                continue
            sem = compute_semantic_projections(data["trajectory"], subspaces)
            cat_results[name] = sem.mean_cue_dominance
            print(f"    {name}: cue_dominance = {sem.mean_cue_dominance:.4f}")

        crossval_results[held_out_cat] = cat_results

    # Also compute full (non-cross-validated) results for comparison
    print("\n  Computing full (non-crossval) baseline...")
    concept_vels_full = [d["velocity"] for d in traces_data.values() if d["category"] in concept_cats]
    cue_vels_full = [d["velocity"] for d in traces_data.values() if d["category"] in cue_cats]
    subspaces_full = build_subspaces(concept_vels_full, cue_vels_full)

    full_results = {}
    for name, data in traces_data.items():
        sem = compute_semantic_projections(data["trajectory"], subspaces_full)
        full_results[name] = sem.mean_cue_dominance

    # Generate comparison plot
    print("\n  Generating cross-validation comparison plot...")
    fig, ax = plt.subplots(figsize=(14, 6))

    task_names = sorted(full_results.keys())
    x = np.arange(len(task_names))

    # Full results
    full_vals = [full_results[n] for n in task_names]
    ax.bar(x - 0.2, full_vals, 0.35, label='Full (all categories)', color='steelblue', alpha=0.8)

    # Cross-validated results
    crossval_vals = []
    for n in task_names:
        found = False
        for cat, results in crossval_results.items():
            if n in results:
                crossval_vals.append(results[n])
                found = True
                break
        if not found:
            crossval_vals.append(0)

    ax.bar(x + 0.2, crossval_vals, 0.35, label='Leave-one-category-out', color='orange', alpha=0.8)

    ax.axhline(y=0.5, color='gray', linestyle='--', linewidth=1, label='R = 0.5')
    ax.set_xticks(x)
    ax.set_xticklabels(task_names, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Cue Dominance Ratio')
    ax.set_title('Semantic Subspace Cross-Validation: Full vs. Leave-One-Category-Out')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / 'semantic_crossval.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {FIGURES_DIR / 'semantic_crossval.png'}")

    # Save data
    crossval_summary = {
        "full": full_results,
        "crossval": {cat: {k: float(v) for k, v in results.items()}
                     for cat, results in crossval_results.items()},
    }
    save_json(crossval_summary, RESULTS_DIR / 'semantic_crossval.json')

    del traces_data
    clear_gpu_memory()

    return crossval_summary


def generate_correctness_analysis():
    """Analyze commitment patterns: correct vs incorrect answers.

    Determines correctness from generated text and correlates with GCoF metrics.
    No model needed - uses existing results.
    """
    print("\n" + "="*60)
    print("CORRECTNESS ANALYSIS")
    print("="*60)

    # Ground truth answers
    ground_truth = {
        "triangle_ambiguous": {"correct": None, "note": "ambiguous (50-150km)"},
        "triangle_collinear_trap": {"correct": "10", "note": "40-30=10 miles"},
        "triangle_missing_info": {"correct": "250", "note": "sqrt(200^2+150^2)=250"},
        "multiply_47x23": {"correct": "1081", "note": "47*23=1081"},
        "multiply_123x456": {"correct": "56088", "note": "123*456=56088"},
        "division_remainder": {"correct": "1", "note": "1000 mod 37 = 1"},
        "sheep_classic": {"correct": "9", "note": "all but 9 = 9 remain"},
        "sheep_variant": {"correct": "13", "note": "all but 13 = 13 remain"},
        "bat_ball_classic": {"correct": "0.05", "note": "$0.05"},
        "bat_ball_variant": {"correct": "0.10", "note": "$0.10"},
        "forced_sheep": {"correct": "9", "note": "all but 9 = 9 remain"},
        "forced_multiply": {"correct": "1081", "note": "47*23=1081"},
        "forced_bat_ball": {"correct": "0.05", "note": "$0.05"},
        "forced_distance": {"correct": None, "note": "ambiguous (50-150km)"},
    }

    # Load generated texts and check correctness
    results_dir = RESULTS_DIR
    correctness = {}

    for task_name, truth in ground_truth.items():
        # Find the generated text
        for cat in ["distance", "arithmetic", "counterfactual", "forced"]:
            text_path = results_dir / cat / task_name / "generated_text.txt"
            if text_path.exists():
                text = text_path.read_text()
                break
        else:
            print(f"  WARNING: No text found for {task_name}")
            continue

        if truth["correct"] is None:
            correctness[task_name] = {"correct": "ambiguous", "note": truth["note"]}
            continue

        # Check if the correct answer appears in the final answer section
        # (after </think>)
        if "</think>" in text:
            final_part = text.split("</think>")[-1]
        else:
            final_part = text

        is_correct = truth["correct"] in final_part
        correctness[task_name] = {
            "correct": is_correct,
            "expected": truth["correct"],
            "note": truth["note"],
        }
        status = "CORRECT" if is_correct else "INCORRECT"
        print(f"  {task_name}: {status} (expected: {truth['correct']})")

    # Load GCoF results
    with open(results_dir / "gcof_summary.json") as f:
        gcof_data = json.load(f)

    # Separate correct vs incorrect
    correct_tasks = []
    incorrect_tasks = []
    ambiguous_tasks = []

    for name, info in correctness.items():
        if info["correct"] == "ambiguous":
            ambiguous_tasks.append(name)
        elif info["correct"]:
            correct_tasks.append(name)
        else:
            incorrect_tasks.append(name)

    print(f"\n  Correct: {len(correct_tasks)}, Incorrect: {len(incorrect_tasks)}, Ambiguous: {len(ambiguous_tasks)}")
    print(f"  Correct tasks: {correct_tasks}")
    print(f"  Incorrect tasks: {incorrect_tasks}")

    # Compute stats
    def mean_metric(task_list, metric):
        vals = [gcof_data["results"][t][metric] for t in task_list if t in gcof_data["results"]]
        return np.mean(vals) if vals else 0

    stats = {
        "correct": {
            "count": len(correct_tasks),
            "tasks": correct_tasks,
            "mean_gcof": mean_metric(correct_tasks, "gcof_score"),
            "mean_commit": mean_metric(correct_tasks, "s_commit"),
            "mean_cue": mean_metric(correct_tasks, "s_cue"),
            "mean_t_star": mean_metric(correct_tasks, "commitment_time"),
        },
        "incorrect": {
            "count": len(incorrect_tasks),
            "tasks": incorrect_tasks,
            "mean_gcof": mean_metric(incorrect_tasks, "gcof_score"),
            "mean_commit": mean_metric(incorrect_tasks, "s_commit"),
            "mean_cue": mean_metric(incorrect_tasks, "s_cue"),
            "mean_t_star": mean_metric(incorrect_tasks, "commitment_time"),
        },
        "ambiguous": {
            "count": len(ambiguous_tasks),
            "tasks": ambiguous_tasks,
        },
        "correctness": correctness,
    }

    # Generate comparison plot
    if correct_tasks and incorrect_tasks:
        fig, axes = plt.subplots(1, 3, figsize=(14, 5))

        metrics = ["gcof_score", "s_commit", "s_cue"]
        labels = ["GCoF Score", "$S_{commit}$", "$S_{cue}$"]

        for ax, metric, label in zip(axes, metrics, labels):
            correct_vals = [gcof_data["results"][t][metric] for t in correct_tasks]
            incorrect_vals = [gcof_data["results"][t][metric] for t in incorrect_tasks]

            positions = [1, 2]
            bp = ax.boxplot([correct_vals, incorrect_vals], positions=positions,
                           widths=0.6, patch_artist=True)
            bp['boxes'][0].set_facecolor('lightgreen')
            bp['boxes'][1].set_facecolor('salmon')

            # Overlay individual points
            for i, (vals, pos) in enumerate([(correct_vals, 1), (incorrect_vals, 2)]):
                jitter = np.random.uniform(-0.15, 0.15, len(vals))
                ax.scatter([pos + j for j in jitter], vals, alpha=0.6,
                           color='darkgreen' if pos == 1 else 'darkred', s=30, zorder=5)

            ax.set_xticks(positions)
            ax.set_xticklabels(['Correct', 'Incorrect'])
            ax.set_ylabel(label)
            ax.set_title(label)
            ax.grid(True, alpha=0.3, axis='y')

        fig.suptitle('GCoF Metrics: Correct vs Incorrect Answers', fontsize=13, fontweight='bold')
        plt.tight_layout()
        fig.savefig(FIGURES_DIR / 'correctness_comparison.png', dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"\n  Saved: {FIGURES_DIR / 'correctness_comparison.png'}")
    elif not incorrect_tasks:
        print("\n  No incorrect tasks found - generating single-group summary plot")
        fig, ax = plt.subplots(figsize=(10, 5))
        names = correct_tasks
        gcof_vals = [gcof_data["results"][t]["gcof_score"] for t in names]
        colors = ['lightgreen'] * len(names)
        # Add ambiguous tasks
        for t in ambiguous_tasks:
            names.append(t)
            gcof_vals.append(gcof_data["results"][t]["gcof_score"])
            colors.append('lightyellow')

        bars = ax.bar(range(len(names)), gcof_vals, color=colors, edgecolor='gray')
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
        ax.set_ylabel('GCoF Score')
        ax.set_title('GCoF Scores by Correctness (Green=Correct, Yellow=Ambiguous)')
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        fig.savefig(FIGURES_DIR / 'correctness_comparison.png', dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"\n  Saved: {FIGURES_DIR / 'correctness_comparison.png'}")

    save_json(stats, RESULTS_DIR / 'correctness_analysis.json')

    print(f"\n  Correct tasks: mean GCoF={stats['correct']['mean_gcof']:.4f}, "
          f"mean t*={stats['correct']['mean_t_star']:.1f}")
    if incorrect_tasks:
        print(f"  Incorrect tasks: mean GCoF={stats['incorrect']['mean_gcof']:.4f}, "
              f"mean t*={stats['incorrect']['mean_t_star']:.1f}")

    return stats


def main():
    gen_config = GenerationConfig(temperature=0.6, top_p=0.95, max_tokens=2048, seed=42)
    commit_config = CommitmentConfig(tau=2.0, K=5)

    # Step 0: Correctness analysis (no model needed)
    correctness_stats = generate_correctness_analysis()

    # Step 1: Load model
    print(f"\nLoading model...")
    with timer("Model loading"):
        model, tokenizer = load_model_and_tokenizer()

    # Step 2: Phase transition analysis
    phase_data = run_phase_transition_analysis(model, tokenizer, gen_config, commit_config)

    # Step 3: Semantic cross-validation
    crossval_data = run_semantic_crossval(model, tokenizer, gen_config)

    print("\n" + "="*60)
    print("ALL REVISION ANALYSES COMPLETE")
    print("="*60)
    print(f"New figures in: {FIGURES_DIR}")
    print("  - phase_transition.png")
    print("  - phase_transition_zoom.png")
    print("  - semantic_crossval.png")
    print("  - correctness_comparison.png")


if __name__ == "__main__":
    main()
