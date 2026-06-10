# src/runner_glove.py
"""Main entry point: run Golden Glove Monte Carlo simulation."""

import sys
from simulate import run_monte_carlo_glove


def main():
    sys.stdout.reconfigure(encoding='utf-8')

    print("=" * 60)
    print("  2026 FIFA World Cup — Golden Glove Prediction")
    print("  Monte Carlo Simulation (10,000 tournaments)")
    print("=" * 60)
    print()

    from config import GOALKEEPERS
    print(f"Goalkeepers tracked: {len(GOALKEEPERS)}")
    print()

    print("Running simulations...")
    probabilities = run_monte_carlo_glove(seed=42)

    print()
    print("-" * 60)
    print(f"{'Rank':<6} {'Goalkeeper':<28} {'Win %':<10}")
    print("-" * 60)

    for rank, (name, prob) in enumerate(probabilities.items(), 1):
        print(f"{rank:<6} {name:<28} {prob*100:>6.1f}%")
        if rank >= 15:
            break

    print("-" * 60)
    print()

    top_5 = list(probabilities.keys())[:5]
    print("Top 5 Most Likely Golden Glove Winners:")
    for i, name in enumerate(top_5, 1):
        print(f"  {i}. {name} ({probabilities[name]*100:.1f}%)")

    print()
    print("Note: Based on team Elo ratings (clean sheet probability) as of June 2026.")
    print("Golden Glove is decided by FIFA Technical Study Group, not stats alone.")
    print("This model weights clean sheets and tournament progression.")
    print("=" * 60)


if __name__ == "__main__":
    main()
