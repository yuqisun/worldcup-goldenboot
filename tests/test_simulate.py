# tests/test_simulate.py
import pytest
import numpy as np
from simulate import (
    simulate_group_stage,
    rank_group,
    determine_qualifiers,
    simulate_tournament,
    build_teams,
    run_monte_carlo,
    play_match,
)
from config import GROUPS, TEAM_ELOS


class TestPlayMatch:
    def test_knockout_draw_resolution(self):
        """Knockout match always produces a winner (no draw)."""
        from elo import EloTeam
        np.random.seed(0)
        t_a = EloTeam("A", 2000, "X")
        t_b = EloTeam("B", 2000, "X")
        goals_a, goals_b = play_match(t_a, t_b, stage="r32")
        assert goals_a != goals_b  # Knockout MUST produce a winner
        assert t_a.matches_played == 1
        assert t_b.matches_played == 1


class TestGroupStage:
    def test_rank_group_deterministic(self):
        """With known results, ranking should be correct."""
        from elo import EloTeam
        teams = {
            "A": EloTeam("A", 2000, "X"),
            "B": EloTeam("B", 1900, "X"),
            "C": EloTeam("C", 1800, "X"),
            "D": EloTeam("D", 1700, "X"),
        }
        teams["A"].points = 9
        teams["A"].goals_scored = 6
        teams["A"].goals_conceded = 0
        teams["A"].matches_played = 3
        teams["B"].points = 6
        teams["B"].goals_scored = 4
        teams["B"].goals_conceded = 2
        teams["B"].matches_played = 3
        teams["C"].points = 3
        teams["C"].goals_scored = 2
        teams["C"].goals_conceded = 4
        teams["C"].matches_played = 3
        teams["D"].points = 0
        teams["D"].goals_scored = 0
        teams["D"].goals_conceded = 6
        teams["D"].matches_played = 3
        ranked = rank_group(teams)
        assert ranked[0].name == "A"
        assert ranked[1].name == "B"
        assert ranked[2].name == "C"
        assert ranked[3].name == "D"

    def test_rank_group_tiebreaker_goal_diff(self):
        """Teams tied on points should be broken by goal difference."""
        from elo import EloTeam
        teams = {
            "A": EloTeam("A", 2000, "X"),
            "B": EloTeam("B", 2000, "X"),
        }
        teams["A"].points = 4
        teams["A"].goals_scored = 5
        teams["A"].goals_conceded = 1
        teams["A"].matches_played = 2
        teams["B"].points = 4
        teams["B"].goals_scored = 3
        teams["B"].goals_conceded = 1
        teams["B"].matches_played = 2
        ranked = rank_group(teams)
        assert ranked[0].name == "A"  # Better GD (4 vs 2)
        assert ranked[1].name == "B"


class TestQualifiers:
    def test_48_team_format(self):
        """12 groups of 4 → top 2 + 8 best 3rd = 32 qualifiers."""
        from elo import EloTeam as ET
        all_groups = {}
        group_names = list("ABCDEFGHIJKL")
        for g in group_names:
            all_groups[g] = {
                f"{g}_T1": _make_team(f"{g}_T1", 9, 5, 1),
                f"{g}_T2": _make_team(f"{g}_T2", 6, 4, 2),
                f"{g}_T3": _make_team(f"{g}_T3", 3, 3, 3),
                f"{g}_T4": _make_team(f"{g}_T4", 0, 1, 5),
            }
        qualifiers, _ = determine_qualifiers(all_groups)
        # 12 groups * 2 = 24 auto + 8 best 3rd = 32
        assert len(qualifiers) == 32


def _make_team(name, points, gf, ga):
    from elo import EloTeam
    t = EloTeam(name, 1800, "X")
    t.points = points
    t.goals_scored = gf
    t.goals_conceded = ga
    t.matches_played = 3
    return t


class TestFullSimulation:
    def test_simulation_returns_winner(self):
        """A single simulation should return a player name and non-empty leaderboard."""
        np.random.seed(42)
        teams = build_teams()
        from players import create_players_from_config
        from config import PLAYERS
        players = create_players_from_config(PLAYERS)
        winner, leaderboard = simulate_tournament(teams, players)
        assert isinstance(winner, str)
        assert len(winner) > 0
        assert winner != "N/A"
        assert len(leaderboard) > 0
        assert leaderboard[0][0] == winner

    def test_multiple_simulations(self):
        """Running N simulations should produce non-empty results."""
        np.random.seed(42)
        from simulate import run_monte_carlo
        results = run_monte_carlo(n_sims=20)
        assert len(results) > 0
        total = sum(results.values())
        assert total == pytest.approx(1.0, abs=0.05)
