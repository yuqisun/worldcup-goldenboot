# src/players.py
"""Player model and goal prediction for Golden Boot simulation."""

from dataclasses import dataclass
import numpy as np
from typing import Dict, List


@dataclass
class Player:
    """Represents a golden boot candidate with scoring statistics."""
    name: str
    team: str
    goals_per_90: float
    goal_share: float
    is_penalty_taker: bool = False
    total_goals: int = 0
    tournaments_won: int = 0

    def reset(self):
        """Reset accumulated stats for a new simulation run."""
        self.total_goals = 0
        self.tournaments_won = 0


def predict_player_goals(
    player: Player,
    team_goals: int,
    minutes_played: float,
    team_had_penalty: bool,
    penalty_goal_prob: float = 0.78,
) -> int:
    """
    Predict how many goals a player scores in a given match.

    The expected goals = team_goals * goal_share * (minutes/90)
    with an additional penalty bonus if the player is the penalty taker
    and the team had a penalty.

    Args:
        player: The player to predict for
        team_goals: Total goals scored by the team in this match
        minutes_played: Minutes the player was on the pitch
        team_had_penalty: Whether the team had a penalty goal in this match
        penalty_goal_prob: Scalar probability of converting a penalty

    Returns:
        Number of goals scored by the player (Poisson draw)
    """
    # Base expected goals from goal share
    expected = team_goals * player.goal_share * (minutes_played / 90.0)

    # Penalty bonus: if team had a penalty and player is the taker
    if team_had_penalty and player.is_penalty_taker:
        expected += penalty_goal_prob

    # Draw from Poisson (floor at 0)
    if expected <= 0:
        return 0

    goals = np.random.poisson(expected)
    return max(0, int(goals))


def create_players_from_config(player_dicts: List[Dict]) -> List[Player]:
    """Factory function to create Player instances from config dicts."""
    players = []
    for i, d in enumerate(player_dicts):
        try:
            players.append(Player(**d))
        except TypeError as e:
            raise TypeError(
                f"Player config at index {i} missing or has invalid fields: {e}"
            ) from e
    return players


@dataclass
class Goalkeeper:
    """Represents a Golden Glove candidate with defensive statistics."""
    name: str
    team: str
    is_first_choice: bool = True
    clean_sheets: int = 0
    tournaments_won: int = 0

    def reset(self):
        """Reset accumulated stats for a new simulation run."""
        self.clean_sheets = 0
        self.tournaments_won = 0


def create_goalkeepers_from_config(gk_dicts: List[Dict]) -> List[Goalkeeper]:
    """Factory function to create Goalkeeper instances from config dicts."""
    goalkeepers = []
    for i, d in enumerate(gk_dicts):
        try:
            goalkeepers.append(Goalkeeper(**d))
        except TypeError as e:
            raise TypeError(
                f"Goalkeeper config at index {i} missing or has invalid fields: {e}"
            ) from e
    return goalkeepers
