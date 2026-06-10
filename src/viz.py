"""Visualization for Golden Boot prediction results."""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List


def plot_probabilities(
    probabilities: Dict[str, float],
    top_n: int = 15,
    save_path: str = "output/golden_boot_probabilities.png",
):
    """Horizontal bar chart of golden boot win probabilities."""
    names = list(probabilities.keys())[:top_n]
    probs = [probabilities[n] * 100 for n in names]

    # Color gradient — gold for highest
    colors = plt.cm.YlOrRd(
        [(1.0 - i / len(names)) * 0.7 + 0.3 for i in range(len(names))]
    )

    fig, ax = plt.subplots(figsize=(12, 8))
    bars = ax.barh(range(len(names)), probs, color=colors, edgecolor='#333', linewidth=0.5)

    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlabel("Probability of Winning Golden Boot (%)", fontsize=12)
    ax.set_title(
        "2026 FIFA World Cup — Golden Boot Win Probability\n"
        "(10,000 Monte Carlo Simulations)",
        fontsize=14, fontweight='bold',
    )
    ax.set_xlim(0, max(probs) * 1.3)
    ax.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Chart saved to {save_path}")
    plt.close()


def plot_goal_histogram(
    goal_distributions: Dict[str, List[int]],
    player_name: str,
    save_path: str = None,
):
    """Histogram of goal counts for a specific player across simulations."""
    if player_name not in goal_distributions:
        print(f"Player {player_name} not found.")
        return

    goals = goal_distributions[player_name]
    fig, ax = plt.subplots(figsize=(10, 6))

    bins = range(0, max(goals) + 3)
    ax.hist(goals, bins=bins, color='#e74c3c', edgecolor='white', alpha=0.85)
    ax.axvline(np.mean(goals), color='#2c3e50', linestyle='--',
               linewidth=2, label=f'Mean: {np.mean(goals):.1f}')

    ax.set_xlabel("Total Goals in Tournament", fontsize=12)
    ax.set_ylabel("Number of Simulations", fontsize=12)
    ax.set_title(
        f"{player_name} — Goal Distribution Across 10,000 Simulations",
        fontsize=14, fontweight='bold',
    )
    ax.legend()

    if save_path is None:
        safe_name = player_name.replace(" ", "_").replace("á", "a").replace("é", "e")
        save_path = f"output/{safe_name}_goals.png"
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Histogram saved to {save_path}")
    plt.close()
