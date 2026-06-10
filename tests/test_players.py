import pytest
import numpy as np
from players import Player, predict_player_goals


class TestPlayer:
    def test_creation(self):
        p = Player(
            name="Kylian Mbappé",
            team="France",
            goals_per_90=0.85,
            goal_share=0.35,
            is_penalty_taker=True,
        )
        assert p.name == "Kylian Mbappé"
        assert p.team == "France"
        assert p.goals_per_90 == 0.85
        assert p.goal_share == 0.35
        assert p.is_penalty_taker is True
        assert p.total_goals == 0
        assert p.tournaments_won == 0

    def test_reset(self):
        p = Player("Test", "Team", 0.5, 0.3, False)
        p.total_goals = 5
        p.tournaments_won = 1
        p.reset()
        assert p.total_goals == 0
        assert p.tournaments_won == 0


class TestPredictPlayerGoals:
    def test_basic_prediction(self, monkeypatch):
        """With deterministic RNG, verify prediction math."""
        monkeypatch.setattr(np.random, "poisson", lambda lam: int(lam))
        p = Player("Test", "Team", 0.5, 0.3, False)
        goals = predict_player_goals(
            player=p,
            team_goals=3,
            minutes_played=90,
            team_had_penalty=True,
        )
        # Expected: team_goals * goal_share = 0.9, minutes/90 = 1.0
        # lambda = 0.9, poisson returns int(0.9) = 0
        assert goals == 0

    def test_penalty_taker_bonus(self, monkeypatch):
        """Penalty taker gets extra expected goals via Poisson lambda increase."""
        # Capture the lambda passed to poisson to verify the bonus is included
        captured_lambdas = []
        def fake_poisson(lam):
            captured_lambdas.append(lam)
            return 0
        monkeypatch.setattr(np.random, "poisson", fake_poisson)
        p = Player("Test", "Team", 0.5, 0.3, True)
        predict_player_goals(p, 2, 90, team_had_penalty=True)
        # With penalty: expected = 2 * 0.3 = 0.6 + 0.78 = 1.38
        assert captured_lambdas[-1] == pytest.approx(1.38, abs=0.01)

    def test_sub_minutes_reduce_goals(self, monkeypatch):
        """Player playing fewer minutes should score fewer goals."""
        monkeypatch.setattr(np.random, "poisson", lambda lam: int(lam))
        p = Player("Test", "Team", 1.0, 0.5, False)
        full_game = predict_player_goals(p, 4, 90, False)
        half_game = predict_player_goals(p, 4, 45, False)
        assert full_game == 2
        assert half_game == 1

    def test_zero_team_goals_returns_zero(self, monkeypatch):
        """When team scores 0, player scores 0 regardless of share."""
        monkeypatch.setattr(np.random, "poisson", lambda lam: int(lam))
        p = Player("Test", "Team", 0.5, 0.3, False)
        goals = predict_player_goals(p, 0, 90, False)
        assert goals == 0

    def test_create_players_from_config(self):
        """Factory creates Player instances from config dicts."""
        from players import create_players_from_config
        configs = [
            {"name": "Test A", "team": "TeamA", "goals_per_90": 0.5, "goal_share": 0.3, "is_penalty_taker": False},
            {"name": "Test B", "team": "TeamB", "goals_per_90": 0.8, "goal_share": 0.4, "is_penalty_taker": True},
        ]
        players = create_players_from_config(configs)
        assert len(players) == 2
        assert players[0].name == "Test A"
        assert players[1].is_penalty_taker is True

    def test_create_players_from_config_bad_input(self):
        """Factory raises clear error on malformed config."""
        from players import create_players_from_config
        configs = [{"name": "Bad", "team": "X"}]  # missing goals_per_90, goal_share
        with pytest.raises(TypeError, match="Player config at index 0"):
            create_players_from_config(configs)
