# src/elo.py
"""Elo rating system for team strength and match simulation."""

from dataclasses import dataclass
import numpy as np

_MATCH_IMBALANCE_FACTOR: float = 0.1  # Inflates total goals for one-sided matches


@dataclass
class EloTeam:
    """Represents a team in the tournament with Elo rating and tournament stats."""
    name: str
    rating: int
    group: str
    goals_scored: int = 0
    goals_conceded: int = 0
    points: int = 0
    matches_played: int = 0
    eliminated: bool = False
    clean_sheet_matches: int = 0

    def reset_tournament(self):
        """Reset tournament stats for a new simulation run."""
        self.goals_scored = 0
        self.goals_conceded = 0
        self.points = 0
        self.matches_played = 0
        self.eliminated = False
        self.clean_sheet_matches = 0

    @property
    def goal_difference(self) -> int:
        return self.goals_scored - self.goals_conceded


def expected_score(rating_a: int, rating_b: int, home_advantage: int = 0) -> float:
    """
    Calculate expected score for team A vs team B using Elo formula.

    Args:
        rating_a: Elo rating of team A
        rating_b: Elo rating of team B
        home_advantage: Elo points to add to team A (for host nations)

    Returns:
        Expected score (probability of team A winning, between 0 and 1)
    """
    effective_rating = rating_a + home_advantage
    return 1.0 / (1.0 + 10.0 ** ((rating_b - effective_rating) / 400.0))


def simulate_match_score(
    rating_a: int,
    rating_b: int,
    home_advantage: int = 0,
    goals_per_match_avg: float = 2.65,
) -> tuple[int, int]:
    """
    Simulate a match scoreline using Poisson models parameterized by Elo ratings.

    The expected goals for each team is proportional to their Elo advantage.
    Goal expectations scale with Elo advantage: a higher rating produces proportionally
    more expected goals based on the Elo win probability.

    Args:
        rating_a: Elo rating of team A
        rating_b: Elo rating of team B
        home_advantage: Elo bonus for home team
        goals_per_match_avg: Average goals per match

    Returns:
        Tuple of (team_a_goals, team_b_goals)
    """
    # Convert Elo difference to goal expectation ratio
    ea = expected_score(rating_a, rating_b, home_advantage)
    eb = 1.0 - ea

    # Split total expected goals by win probability
    total_expected = goals_per_match_avg * (1.0 + _MATCH_IMBALANCE_FACTOR * abs(ea - 0.5))

    lambda_a = total_expected * ea
    lambda_b = total_expected * eb

    # Poisson draw for each team
    goals_a = np.random.poisson(lambda_a)
    goals_b = np.random.poisson(lambda_b)

    return int(goals_a), int(goals_b)
