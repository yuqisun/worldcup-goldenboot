"""Generate Golden Boot probability chart from full Monte Carlo simulation."""
import sys
from pathlib import Path

# Add src to path so imports work
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from simulate import run_monte_carlo
from viz import plot_probabilities

print("Running 10,000 simulations for chart...")
probabilities = run_monte_carlo(seed=42)
plot_probabilities(probabilities)
print("Done.")
