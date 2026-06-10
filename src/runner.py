# src/runner.py
"""Main entry point: run Monte Carlo simulation and output results."""

import sys
import numpy as np
from simulate import run_monte_carlo, build_teams


def main():
    sys.stdout.reconfigure(encoding='utf-8')

    print("=" * 60)
    print("  2026 FIFA World Cup — Golden Boot Prediction")
    print("  Monte Carlo Simulation (10,000 tournaments)")
    print("=" * 60)
    print()

    # Verify data integrity
    teams = build_teams()
    print(f"Teams loaded: {len(teams)}")

    from config import PLAYERS
    print(f"Players tracked: {len(PLAYERS)}")
    print()

    # Run simulation
    print("Running simulations...")
    probabilities = run_monte_carlo(seed=42)

    # Output results
    print()
    print("-" * 60)
    print(f"{'Rank':<6} {'Player':<24} {'Win %':<10}")
    print("-" * 60)

    for rank, (name, prob) in enumerate(probabilities.items(), 1):
        print(f"{rank:<6} {name:<24} {prob*100:>6.1f}%")
        if rank >= 15:
            break

    print("-" * 60)
    print()

    # Top 5 insight
    top_5 = list(probabilities.keys())[:5]
    print("Top 5 Most Likely Golden Boot Winners:")
    for i, name in enumerate(top_5, 1):
        print(f"  {i}. {name} ({probabilities[name]*100:.1f}%)")

    print()
    print("Note: Based on Elo ratings and player statistics as of June 2026.")
    print("This is a statistical model — real outcomes may vary.")
    print("=" * 60)


if __name__ == "__main__":
    main()
