# tests/test_elo.py
import pytest
import numpy as np
from elo import EloTeam, expected_score, simulate_match_score


class TestEloTeam:
    def test_team_creation(self):
        team = EloTeam("Brazil", rating=2100, group="C")
        assert team.name == "Brazil"
        assert team.rating == 2100
        assert team.group == "C"
        assert team.goals_scored == 0
        assert team.goals_conceded == 0
        assert team.points == 0

    def test_team_reset(self):
        team = EloTeam("Brazil", rating=2100, group="C")
        team.goals_scored = 5
        team.goals_conceded = 3
        team.points = 6
        team.matches_played = 4
        team.eliminated = True
        team.reset_tournament()
        assert team.goals_scored == 0
        assert team.goals_conceded == 0
        assert team.points == 0
        assert team.matches_played == 0
        assert team.eliminated is False


class TestExpectedScore:
    def test_equal_ratings(self):
        """Two teams with equal ratings should have 50-50 expected score."""
        score = expected_score(2000, 2000)
        assert score == pytest.approx(0.5, abs=0.01)

    def test_higher_rated_favored(self):
        """Higher rated team should have > 0.5 expected score."""
        score = expected_score(2100, 1900)
        assert score > 0.5

    def test_symmetry(self):
        """E_A + E_B should be 1.0."""
        ea = expected_score(2100, 1800)
        eb = expected_score(1800, 2100)
        assert ea + eb == pytest.approx(1.0, abs=0.001)

    def test_home_advantage(self):
        """Home advantage should boost expected score."""
        no_home = expected_score(2000, 2000)
        with_home = expected_score(2000, 2000, home_advantage=50)
        assert with_home > no_home

    def test_large_gap(self):
        """A 400-point gap should give ~91% expected score."""
        score = expected_score(2200, 1800)
        assert score == pytest.approx(0.91, abs=0.02)


class TestSimulateMatch:
    def test_returns_valid_score(self):
        home, away = simulate_match_score(2000, 1800)
        assert home >= 0
        assert away >= 0
        assert home + away >= 0

    def test_strong_team_scores_more_on_average(self):
        """With deterministic RNG, stronger team wins more."""
        results = []
        for seed in range(100):
            np.random.seed(seed)
            home, away = simulate_match_score(2200, 1600)
            results.append(home > away)
        win_rate = sum(results) / len(results)
        assert win_rate > 0.90
