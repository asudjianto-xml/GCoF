#!/usr/bin/env python3
"""Multi-seed analysis: 3 seeds on 2 representative tasks."""
import sys, os, json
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

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(_SCRIPT_DIR, "results")
FIGURES_DIR = os.path.join(_SCRIPT_DIR, "figures")


def main():
    print("Loading model...")
    model, tokenizer = load_model_and_tokenizer()
    think_end_id = find_think_end_token_id(tokenizer)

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
            "mean_t_star": float(np.mean(t_stars)),
            "std_t_star": float(np.std(t_stars)),
            "mean_s_commit": float(np.mean(s_commits)),
            "std_s_commit": float(np.std(s_commits)),
        }
        results[task.name] = task_results
        s = task_results["summary"]
        print(f"  Summary: t* = {s['mean_t_star']:.1f} ± {s['std_t_star']:.1f}")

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

        for bar, val in zip(bars1, t_stars):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                    str(val), ha='center', va='bottom', fontsize=9, fontweight='bold')

        ax.set_xlabel("Seed", fontsize=11)
        ax.set_ylabel("Token Step", fontsize=11)
        s = tr["summary"]
        ax.set_title(f"{task.name}\nt* = {s['mean_t_star']:.1f} ± {s['std_t_star']:.1f}", fontsize=11)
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

    print("\n" + "=" * 60)
    print("MULTI-SEED ANALYSIS COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
