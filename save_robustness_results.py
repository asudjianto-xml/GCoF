#!/usr/bin/env python3
"""Save threshold sensitivity results from logged output and generate plots."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

# Task names in order they ran
task_names = [
    "triangle_ambiguous", "triangle_collinear_trap", "triangle_missing_info",
    "multiply_47x23", "multiply_123x456", "division_remainder",
    "sheep_classic", "sheep_variant", "bat_ball_classic", "bat_ball_variant",
    "forced_sheep", "forced_multiply", "forced_bat_ball", "forced_distance"
]

# Results from log (in order)
tau_results = [
    (21, 21, 22),   # triangle_ambiguous
    (6, 12, 12),    # triangle_collinear_trap
    (18, 20, 32),   # triangle_missing_info
    (5, 5, 5),      # multiply_47x23
    (5, 5, 5),      # multiply_123x456
    (2, 2, 2),      # division_remainder
    (4, 12, 12),    # sheep_classic
    (12, 12, 12),   # sheep_variant
    (11, 11, 11),   # bat_ball_classic
    (11, 11, 11),   # bat_ball_variant
    (5, 5, 5),      # forced_sheep
    (5, 5, 5),      # forced_multiply
    (11, 11, 11),   # forced_bat_ball
    (5, 5, 5),      # forced_distance
]

think_ends = [283, 156, 207, 109, 137, 124, 85, 104, 858, 1214, 81, 110, 180, 1814]

# Build JSON
results = {}
taus = [1.5, 2.0, 2.5]
for i, name in enumerate(task_names):
    results[name] = {}
    for j, tau in enumerate(taus):
        results[name][f"tau_{tau}"] = {
            "t_star": tau_results[i][j],
            "think_end": think_ends[i],
        }

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(_SCRIPT_DIR, "results")
FIGURES_DIR = os.path.join(_SCRIPT_DIR, "figures")

with open(os.path.join(RESULTS_DIR, "threshold_sensitivity.json"), "w") as f:
    json.dump(results, f, indent=2)
print("Saved threshold_sensitivity.json")

# Plot
fig, ax = plt.subplots(figsize=(14, 5))
x = np.arange(len(task_names))
width = 0.25
colors = ['#4ECDC4', '#FF6B6B', '#45B7D1']

for j, tau in enumerate(taus):
    t_stars = [tau_results[i][j] for i in range(len(task_names))]
    ax.bar(x + (j - 1) * width, t_stars, width, label=f"τ = {tau}", color=colors[j], alpha=0.85)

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
print("Saved threshold_sensitivity.png")

# Print summary
print("\n--- Threshold Sensitivity Summary ---")
identical = 0
for i, name in enumerate(task_names):
    t15, t20, t25 = tau_results[i]
    marker = "  ✓ identical" if t15 == t20 == t25 else ""
    if t15 == t20 == t25:
        identical += 1
    print(f"  {name}: τ=1.5→{t15}, τ=2.0→{t20}, τ=2.5→{t25}{marker}")
print(f"\n  {identical}/14 tasks have identical t* across all τ values")
