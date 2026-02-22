#!/usr/bin/env python3
"""
Robustness analyses for GCoF paper revision:
1. Threshold sensitivity: τ ∈ {1.5, 2.0, 2.5} with K=5
2. Multi-seed: seeds {42, 123, 7} on 2 representative tasks
"""

import sys
import os
import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gcof.config import GenerationConfig, CommitmentConfig
from gcof.model_loader import load_model_and_tokenizer, find_think_end_token_id
from gcof.generation import generate_with_trace
from gcof.commitment import compute_commitment
from gcof.experiments import get_tasks
from gcof.utils import clear_gpu_memory, save_json

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
FIGURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")


def detect_commitment(margins_final_layer, tau, K):
    """Detect commitment time with given tau and K."""
    T = len(margins_final_layer)
    for t in range(T - K + 1):
        if all(margins_final_layer[t + k] > tau for k in range(K)):
            return t
    return T - 1


def run_threshold_sensitivity(model, tokenizer, think_end_id):
    """Run threshold sensitivity: τ ∈ {1.5, 2.0, 2.5} on all 14 tasks."""
    print("\n" + "=" * 60)
    print("THRESHOLD SENSITIVITY ANALYSIS")
    print("=" * 60)

    taus = [1.5, 2.0, 2.5]
    K = 5
    all_tasks = get_tasks()
    gen_config = GenerationConfig(temperature=0.6, top_p=0.95, max_tokens=2048, seed=42)

    # Generate traces and compute margins (once per task)
    results = {}
    for task in all_tasks:
        print(f"\n--- {task.name} ---")
        trace = generate_with_trace(model, tokenizer, task.prompt, config=gen_config)
        commit_config = CommitmentConfig(tau=2.0, K=K)
        commit = compute_commitment(model, trace.hidden_states, trace.token_ids, commit_config)

        margins_final = commit.margins[:, -1]  # final layer

        task_results = {}
        for tau in taus:
            t_star = detect_commitment(margins_final, tau, K)
            task_results[f"tau_{tau}"] = {
                "t_star": int(t_star),
                "think_end": int(trace.think_end_idx) if trace.think_end_idx else None,
            }

        results[task.name] = task_results
        print(f"  τ=1.5→t*={task_results['tau_1.5']['t_star']}, "
              f"τ=2.0→t*={task_results['tau_2.0']['t_star']}, "
              f"τ=2.5→t*={task_results['tau_2.5']['t_star']}")

        clear_gpu_memory()

    save_json(results, Path(os.path.join(RESULTS_DIR, "threshold_sensitivity.json")))

    # Plot
    fig, ax = plt.subplots(figsize=(14, 5))
    task_names = [t.name for t in all_tasks]
    x = np.arange(len(task_names))
    width = 0.25
    colors = ['#4ECDC4', '#FF6B6B', '#45B7D1']

    for i, tau in enumerate(taus):
        t_stars = [results[name][f"tau_{tau}"]["t_star"] for name in task_names]
        ax.bar(x + (i - 1) * width, t_stars, width, label=f"τ = {tau}", color=colors[i], alpha=0.85)

    ax.set_xlabel("Task", fontsize=11)
    ax.set_ylabel("Commitment Time t*", fontsize=11)
    ax.set_title("Threshold Sensitivity: t* across τ ∈ {1.5, 2.0, 2.5} (K=5)", fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(task_names, rotation=45, ha='right', fontsize=8)
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    for d in [RESULTS_DIR, FIGURES_DIR]:
        plt.savefig(os.path.join(d, "threshold_sensitivity.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved threshold_sensitivity.png")
    return results


def run_multi_seed(model, tokenizer, think_end_id):
    """Run 3 seeds on 2 representative tasks."""
    print("\n" + "=" * 60)
    print("MULTI-SEED ANALYSIS")
    print("=" * 60)

    seeds = [42, 123, 7]
    K = 5
    tau = 2.0

    all_tasks = get_tasks()
    target_names = ["bat_ball_classic", "multiply_47x23"]
    tasks = [t for t in all_tasks if t.name in target_names]

    results = {}
    for task in tasks:
        print(f"\n--- {task.name} ---")
        task_results = {}

        for seed in seeds:
            print(f"  Seed {seed}...")
            gen_config = GenerationConfig(temperature=0.6, top_p=0.95, max_tokens=2048, seed=seed)
            trace = generate_with_trace(model, tokenizer, task.prompt, config=gen_config)
            commit_config = CommitmentConfig(tau=tau, K=K)
            commit = compute_commitment(model, trace.hidden_states, trace.token_ids, commit_config)

            t_star = int(commit.commitment_time) if commit.commitment_time is not None else None
            t_think = int(trace.think_end_idx) if trace.think_end_idx else None
            s_commit = float(max(0, 1 - t_star / t_think)) if t_star is not None and t_think else None

            task_results[f"seed_{seed}"] = {
                "t_star": t_star,
                "think_end": t_think,
                "total_tokens": len(trace.token_ids),
                "s_commit": s_commit,
            }
            print(f"    t*={t_star}, think_end={t_think}, T={len(trace.token_ids)}")
            clear_gpu_memory()

        # Summary
        t_stars = [task_results[f"seed_{s}"]["t_star"] for s in seeds if task_results[f"seed_{s}"]["t_star"] is not None]
        s_commits = [task_results[f"seed_{s}"]["s_commit"] for s in seeds if task_results[f"seed_{s}"]["s_commit"] is not None]

        task_results["summary"] = {
            "mean_t_star": float(np.mean(t_stars)) if t_stars else None,
            "std_t_star": float(np.std(t_stars)) if t_stars else None,
            "mean_s_commit": float(np.mean(s_commits)) if s_commits else None,
            "std_s_commit": float(np.std(s_commits)) if s_commits else None,
        }
        results[task.name] = task_results
        summ = task_results["summary"]
        print(f"  Summary: t* = {summ['mean_t_star']:.1f} ± {summ['std_t_star']:.1f}")

    save_json(results, Path(os.path.join(RESULTS_DIR, "multi_seed.json")))

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    for idx, task in enumerate(tasks):
        ax = axes[idx]
        tr = results[task.name]

        t_stars = [tr[f"seed_{s}"]["t_star"] for s in seeds]
        think_ends = [tr[f"seed_{s}"]["think_end"] for s in seeds]

        x = np.arange(len(seeds))
        bars1 = ax.bar(x - 0.15, t_stars, 0.3, label="t* (commitment)", color='tab:orange', alpha=0.85)
        bars2 = ax.bar(x + 0.15, think_ends, 0.3, label="t_think (</think>)", color='tab:green', alpha=0.85)

        # Add value labels on commitment bars
        for bar, val in zip(bars1, t_stars):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                    str(val), ha='center', va='bottom', fontsize=9, fontweight='bold')

        ax.set_xlabel("Seed", fontsize=11)
        ax.set_ylabel("Token Step", fontsize=11)
        summ = tr["summary"]
        ax.set_title(f"{task.name}\nt* = {summ['mean_t_star']:.1f} ± {summ['std_t_star']:.1f}",
                     fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels([str(s) for s in seeds])
        ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=0.3)

    plt.suptitle("Multi-Seed Robustness (3 seeds × 2 tasks)", fontweight='bold', fontsize=13)
    plt.tight_layout()

    for d in [RESULTS_DIR, FIGURES_DIR]:
        plt.savefig(os.path.join(d, "multi_seed.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved multi_seed.png")
    return results


def main():
    print("Loading model...")
    model, tokenizer = load_model_and_tokenizer()
    think_end_id = find_think_end_token_id(tokenizer)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # Run both analyses
    threshold_results = run_threshold_sensitivity(model, tokenizer, think_end_id)
    seed_results = run_multi_seed(model, tokenizer, think_end_id)

    print("\n" + "=" * 60)
    print("ALL ROBUSTNESS ANALYSES COMPLETE")
    print("=" * 60)

    print("\n--- Threshold Sensitivity Summary ---")
    for task_name, tr in threshold_results.items():
        t15 = tr["tau_1.5"]["t_star"]
        t20 = tr["tau_2.0"]["t_star"]
        t25 = tr["tau_2.5"]["t_star"]
        print(f"  {task_name}: τ=1.5→{t15}, τ=2.0→{t20}, τ=2.5→{t25}")

    print("\n--- Multi-Seed Summary ---")
    for task_name, tr in seed_results.items():
        s = tr["summary"]
        print(f"  {task_name}: t* = {s['mean_t_star']:.1f} ± {s['std_t_star']:.1f}, "
              f"S_commit = {s['mean_s_commit']:.3f} ± {s['std_s_commit']:.3f}")


if __name__ == "__main__":
    main()
