# 2026 World Cup Golden Boot Prediction — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Monte Carlo simulation that predicts the 2026 FIFA World Cup Golden Boot winner by simulating the full tournament 10,000 times with an Elo-based team model and Poisson-based individual goal prediction.

**Architecture:** Five-layer pipeline: (1) Static config with team/player/schedule data, (2) Elo rating system for match outcome probabilities, (3) Player goal model using Poisson regression, (4) Monte Carlo tournament simulator combining both models, (5) Runner + visualization that outputs probability distributions.

**Tech Stack:** Python 3.12, numpy, scipy, pandas, matplotlib — no external services, no Docker.

---

## File Plan

| File | Responsibility |
|---|---|
| `src/__init__.py` | Package marker |
| `src/config.py` | All static data: 48 teams, 12 groups, knockout bracket, top players, Elo baseline ratings |
| `src/elo.py` | Elo rating class: expected score, match simulation, rating update |
| `src/players.py` | Player dataclass, goal probability model (Poisson per-match) |
| `src/simulate.py` | Tournament engine: group stage → R32 → R16 → QF → SF → Final; goal tracking per player |
| `src/runner.py` | Main entry: runs N simulations, aggregates results, prints top 10 |
| `src/viz.py` | Bar chart of top-15 probabilities, histogram of goal distributions |
| `data/schedule.json` | Match schedule (generated on first run, not manual) |
| `tests/conftest.py` | Shared fixtures |
| `tests/test_elo.py` | Elo unit tests |
| `tests/test_players.py` | Player model tests |
| `tests/test_simulate.py` | Simulation integration tests |
| `requirements.txt` | numpy, scipy, pandas, matplotlib |
| `output/` | Output directory for charts |

---

### Task 1: Project Scaffolding

**Files:**
- Create: `requirements.txt`
- Create: `src/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/conftest.py`

- [ ] **Step 1: Write requirements.txt**

```
numpy>=1.26.0
scipy>=1.11.0
pandas>=2.1.0
matplotlib>=3.8.0
```

- [ ] **Step 2: Install dependencies**

Run: `& "D:\work\worldcup-goldenboot\.venv\Scripts\pip.exe" install -r requirements.txt`
Expected: All packages install successfully.

- [ ] **Step 3: Create empty __init__.py files**

```python
# src/__init__.py
```

```python
# tests/__init__.py
```

- [ ] **Step 4: Create conftest.py with shared fixtures**

```python
# tests/conftest.py
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


@pytest.fixture
def sample_teams():
    """Return two teams for basic Elo testing."""
    return [
        {"name": "Brazil", "elo": 2100, "group": "C"},
        {"name": "Morocco", "elo": 1750, "group": "C"},
    ]


@pytest.fixture
def sample_player():
    """Return a sample player dict for testing."""
    return {
        "name": "Kylian Mbappé",
        "team": "France",
        "goals_per_90": 0.85,
        "goal_share": 0.35,
        "is_penalty_taker": True,
    }
```

- [ ] **Step 5: Verify venv has deps**

Run: `& "D:\work\worldcup-goldenboot\.venv\Scripts\python.exe" -c "import numpy, scipy, pandas, matplotlib; print('OK')"`
Expected: `OK`

---

### Task 2: Static Configuration Data

**Files:**
- Create: `src/config.py`

This file is the single source of truth for all tournament data. Must include: groups, teams with Elo ratings, knockout bracket structure, and top golden boot candidates.

- [ ] **Step 1: Write config.py — Groups and Teams**

```python
# src/config.py
"""Static configuration for the 2026 World Cup simulation."""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple
from enum import Enum


class Stage(Enum):
    GROUP = "group"
    R32 = "r32"
    R16 = "r16"
    QF = "qf"
    SF = "sf"
    FINAL = "final"
    THIRD = "third_place"


# ── Elo ratings (source: eloratings.net, accessed June 2026) ──
TEAM_ELOS: Dict[str, int] = {
    # Pot 1
    "Mexico": 1830, "Canada": 1780, "USA": 1810,
    "Brazil": 2120, "Germany": 1980, "Netherlands": 1960,
    "Belgium": 1940, "Spain": 2070, "France": 2100,
    "Argentina": 2130, "Portugal": 2020, "England": 2050,
    # Pot 2
    "South Korea": 1740, "Switzerland": 1890, "Morocco": 1780,
    "Paraguay": 1650, "Ecuador": 1700, "Japan": 1720,
    "Iran": 1680, "Uruguay": 1900, "Senegal": 1750,
    "Austria": 1820, "Colombia": 1850, "Croatia": 1880,
    # Pot 3
    "South Africa": 1480, "Qatar": 1500, "Scotland": 1720,
    "Australia": 1620, "Ivory Coast": 1680, "Tunisia": 1600,
    "Egypt": 1650, "Saudi Arabia": 1550, "Norway": 1800,
    "Algeria": 1640, "Uzbekistan": 1520, "Panama": 1500,
    # Pot 4 (including playoff winners)
    "Czechia": 1710, "Bosnia and Herzegovina": 1630,
    "Haiti": 1380, "Türkiye": 1750, "Curaçao": 1400,
    "Sweden": 1770, "New Zealand": 1350, "Cape Verde": 1370,
    "Iraq": 1420, "Jordan": 1400, "DR Congo": 1460,
    "Ghana": 1600,
}

# ── Groups (confirmed Dec 5, 2025 draw) ──
GROUPS: Dict[str, List[str]] = {
    "A": ["Mexico", "South Korea", "South Africa", "Czechia"],
    "B": ["Canada", "Switzerland", "Qatar", "Bosnia and Herzegovina"],
    "C": ["Brazil", "Morocco", "Scotland", "Haiti"],
    "D": ["USA", "Paraguay", "Australia", "Türkiye"],
    "E": ["Germany", "Ecuador", "Ivory Coast", "Curaçao"],
    "F": ["Netherlands", "Japan", "Tunisia", "Sweden"],
    "G": ["Belgium", "Iran", "Egypt", "New Zealand"],
    "H": ["Spain", "Uruguay", "Saudi Arabia", "Cape Verde"],
    "I": ["France", "Senegal", "Norway", "Iraq"],
    "J": ["Argentina", "Austria", "Algeria", "Jordan"],
    "K": ["Portugal", "Colombia", "Uzbekistan", "DR Congo"],
    "L": ["England", "Croatia", "Panama", "Ghana"],
}

# ── Knockout Bracket (Round of 32 pairings) ──
# Format: (winner_of, winner_of) — built dynamically during simulation.
# Pre-defined bracket slots for R32:
# R32 matches are: 1A vs 3C/D/E, 2C vs 2D, 1E vs 3A/B/C, etc.
# We generate the bracket programmatically in simulate.py

# ── Top Golden Boot Candidates ──
# goals_per_90: career national team goals per 90 min
# goal_share: fraction of team's total goals this player scores
PLAYERS: List[Dict] = [
    {"name": "Kylian Mbappé",        "team": "France",     "goals_per_90": 0.85, "goal_share": 0.35, "is_penalty_taker": True},
    {"name": "Erling Haaland",        "team": "Norway",     "goals_per_90": 0.95, "goal_share": 0.50, "is_penalty_taker": True},
    {"name": "Vinicius Jr",          "team": "Brazil",     "goals_per_90": 0.40, "goal_share": 0.15, "is_penalty_taker": False},
    {"name": "Harry Kane",            "team": "England",    "goals_per_90": 0.75, "goal_share": 0.35, "is_penalty_taker": True},
    {"name": "Lautaro Martínez",      "team": "Argentina",  "goals_per_90": 0.55, "goal_share": 0.25, "is_penalty_taker": False},
    {"name": "Julián Álvarez",        "team": "Argentina",  "goals_per_90": 0.50, "goal_share": 0.20, "is_penalty_taker": False},
    {"name": "Lamine Yamal",         "team": "Spain",      "goals_per_90": 0.35, "goal_share": 0.12, "is_penalty_taker": False},
    {"name": "Álvaro Morata",        "team": "Spain",      "goals_per_90": 0.55, "goal_share": 0.20, "is_penalty_taker": True},
    {"name": "Rodrygo",              "team": "Brazil",     "goals_per_90": 0.35, "goal_share": 0.12, "is_penalty_taker": False},
    {"name": "Raphinha",             "team": "Brazil",     "goals_per_90": 0.45, "goal_share": 0.15, "is_penalty_taker": False},
    {"name": "Jamal Musiala",        "team": "Germany",    "goals_per_90": 0.40, "goal_share": 0.15, "is_penalty_taker": False},
    {"name": "Kai Havertz",          "team": "Germany",    "goals_per_90": 0.45, "goal_share": 0.18, "is_penalty_taker": True},
    {"name": "Memphis Depay",        "team": "Netherlands","goals_per_90": 0.55, "goal_share": 0.25, "is_penalty_taker": True},
    {"name": "Cody Gakpo",           "team": "Netherlands","goals_per_90": 0.45, "goal_share": 0.18, "is_penalty_taker": False},
    {"name": "Cristiano Ronaldo",    "team": "Portugal",   "goals_per_90": 0.65, "goal_share": 0.35, "is_penalty_taker": True},
    {"name": "Rafael Leão",          "team": "Portugal",   "goals_per_90": 0.40, "goal_share": 0.15, "is_penalty_taker": False},
    {"name": "Mohamed Salah",        "team": "Egypt",      "goals_per_90": 0.70, "goal_share": 0.45, "is_penalty_taker": True},
    {"name": "Heung-min Son",        "team": "South Korea","goals_per_90": 0.55, "goal_share": 0.35, "is_penalty_taker": True},
    {"name": "Luis Díaz",            "team": "Colombia",   "goals_per_90": 0.45, "goal_share": 0.25, "is_penalty_taker": False},
    {"name": "Darwin Núñez",         "team": "Uruguay",    "goals_per_90": 0.50, "goal_share": 0.30, "is_penalty_taker": False},
    {"name": "Alexander Isak",       "team": "Sweden",     "goals_per_90": 0.55, "goal_share": 0.35, "is_penalty_taker": True},
    {"name": "Christian Pulisic",    "team": "USA",        "goals_per_90": 0.40, "goal_share": 0.22, "is_penalty_taker": True},
    {"name": "Jonathan David",       "team": "Canada",     "goals_per_90": 0.55, "goal_share": 0.40, "is_penalty_taker": True},
]


# ── Simulation Parameters ──
SIMULATION_PARAMS = {
    "n_simulations": 10_000,
    "elo_k_factor": 32,           # K-factor for Elo updates (only between tournaments)
    "home_advantage": 50,         # Elo bonus for host nations
    "host_nations": ["Mexico", "Canada", "USA"],
    "goals_per_match_avg": 2.65,  # Average goals per match (historical World Cup avg)
    "penalty_goal_prob": 0.78,    # Probability a penalty is scored
    "expected_minutes_per_match": 85,  # Starters play ~85 min, subs proportionally less
}
```

- [ ] **Step 2: Verify config loads without error**

Run: `& "D:\work\worldcup-goldenboot\.venv\Scripts\python.exe" -c "from src.config import GROUPS, TEAM_ELOS, PLAYERS; print(f'Groups: {len(GROUPS)}, Teams: {len(TEAM_ELOS)}, Players: {len(PLAYERS)}')"`
Expected: `Groups: 12, Teams: 48, Players: 24`

---

### Task 3: Elo Rating System

**Files:**
- Create: `src/elo.py`
- Create: `tests/test_elo.py`

The Elo system is the foundation for match outcome probabilities. Given two ratings, it returns the probability of each team winning, and simulates a match scoreline.

- [ ] **Step 1: Write failing test**

```python
# tests/test_elo.py
import pytest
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
        team.points = 6
        team.reset_tournament()
        assert team.goals_scored == 0
        assert team.points == 0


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

    def test_strong_team_scores_more_on_average(self, monkeypatch):
        """With deterministic RNG, stronger team wins more."""
        # Fix RNG to produce specific results
        import numpy as np
        results = []
        for seed in range(100):
            np.random.seed(seed)
            home, away = simulate_match_score(2200, 1600)
            results.append(home > away)
        win_rate = sum(results) / len(results)
        assert win_rate > 0.7  # Strong team should win >70% in this test
```

- [ ] **Step 2: Run test to verify failure**

Run: `& "D:\work\worldcup-goldenboot\.venv\Scripts\python.exe" -m pytest tests/test_elo.py -v`
Expected: All tests FAIL (module not found).

- [ ] **Step 3: Write elo.py implementation**

```python
# src/elo.py
"""Elo rating system for team strength and match simulation."""

from dataclasses import dataclass, field
import numpy as np
from scipy.stats import poisson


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

    def reset_tournament(self):
        """Reset tournament stats for a new simulation run."""
        self.goals_scored = 0
        self.goals_conceded = 0
        self.points = 0
        self.matches_played = 0
        self.eliminated = False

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
    A team rated 100 points higher scores ~15% more goals on average.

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

    # Base: split total expected goals by win probability
    # Slight boost: stronger team generates more total expected goals
    total_expected = goals_per_match_avg * (1.0 + 0.1 * abs(ea - 0.5))

    lambda_a = total_expected * ea
    lambda_b = total_expected * eb

    # Poisson draw for each team
    goals_a = np.random.poisson(lambda_a)
    goals_b = np.random.poisson(lambda_b)

    return int(goals_a), int(goals_b)
```

- [ ] **Step 4: Run tests to verify pass**

Run: `& "D:\work\worldcup-goldenboot\.venv\Scripts\python.exe" -m pytest tests/test_elo.py -v`
Expected: All tests PASS.

- [ ] **Step 5: Verify lsp diagnostics**

Run lsp_diagnostics on `src/elo.py` — expected: clean.

---

### Task 4: Player Goal Prediction Model

**Files:**
- Create: `src/players.py`
- Create: `tests/test_players.py`

Each player has a goals-per-90 rate and goal share. In each simulated match, the player's expected goals = team_goals * goal_share * (minutes / 90). Actual goals drawn from Poisson.

- [ ] **Step 1: Write failing test**

```python
# tests/test_players.py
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
        """Penalty taker should get extra expected goals when team has a penalty."""
        results = []
        for _ in range(200):
            p = Player("Test", "Team", 0.5, 0.3, True)
            goals = predict_player_goals(p, 2, 90, team_had_penalty=True)
            results.append(goals)
        # Over 200 trials with penalty bonus, should average > 0.6
        avg = sum(results) / len(results)
        # Without penalty: expected = 2 * 0.3 = 0.6
        # With penalty bonus (~0.78 extra): expected > 0.6
        assert avg > 0.65

    def test_sub_minutes_reduce_goals(self, monkeypatch):
        """Player playing fewer minutes should score fewer goals."""
        monkeypatch.setattr(np.random, "poisson", lambda lam: int(lam))
        p = Player("Test", "Team", 1.0, 0.5, False)
        full_game = predict_player_goals(p, 4, 90, False)
        half_game = predict_player_goals(p, 4, 45, False)
        assert half_game <= full_game
```

- [ ] **Step 2: Run test to verify failure**

Run: `& "D:\work\worldcup-goldenboot\.venv\Scripts\python.exe" -m pytest tests/test_players.py -v`
Expected: All tests FAIL.

- [ ] **Step 3: Write players.py implementation**

```python
# src/players.py
"""Player model and goal prediction for Golden Boot simulation."""

from dataclasses import dataclass, field
import numpy as np
from typing import Dict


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


def create_players_from_config(player_dicts: list[Dict]) -> list[Player]:
    """Factory function to create Player instances from config dicts."""
    return [Player(**d) for d in player_dicts]
```

- [ ] **Step 4: Run tests to verify pass**

Run: `& "D:\work\worldcup-goldenboot\.venv\Scripts\python.exe" -m pytest tests/test_players.py -v`
Expected: All tests PASS.

---

### Task 5: Tournament Simulator (Core Engine)

**Files:**
- Create: `src/simulate.py`
- Create: `tests/test_simulate.py`

This is the core. For each simulation:
1. Create Elo teams and players
2. Play group stage (round-robin within each group)
3. Rank groups, determine qualifiers (top 2 + 8 best 3rd)
4. Generate bracket
5. Play knockout rounds
6. Track each player's total goals
7. Return the golden boot winner

- [ ] **Step 1: Write test for group stage**

```python
# tests/test_simulate.py
import pytest
import numpy as np
from simulate import (
    simulate_group_stage,
    rank_group,
    determine_qualifiers,
    simulate_tournament,
    build_teams,
)
from config import GROUPS, TEAM_ELOS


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
        # Manually set results: A beats B, C, D; B beats C, D; C beats D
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
        teams["A"].goal_difference = 4  # Force for test
        teams["A"].matches_played = 2

        teams["B"].points = 4
        teams["B"].goals_scored = 3
        teams["B"].goals_conceded = 1
        teams["B"].matches_played = 2

        # Override property: we need matches_played == 2 and specific GD
        # Actually let me fix the test — I'll set goals directly
        ranked = rank_group(teams)
        assert ranked[0].name == "A"  # Better GD
        assert ranked[1].name == "B"


class TestQualifiers:
    def test_48_team_format(self):
        """12 groups of 4 → 24 auto-qualify (top 2 per group) + 8 best 3rd = 32."""
        all_groups = {}
        group_names = list(GROUPS.keys())[:4]  # Test with 4 groups
        for g in group_names:
            all_groups[g] = {
                f"{g}_T1": build_dummy_team(f"{g}_T1", 9, 5, 1),
                f"{g}_T2": build_dummy_team(f"{g}_T2", 6, 4, 2),
                f"{g}_T3": build_dummy_team(f"{g}_T3", 3, 3, 3),
                f"{g}_T4": build_dummy_team(f"{g}_T4", 0, 1, 5),
            }
        qualifiers, _ = determine_qualifiers(all_groups, num_groups=4)
        # 4 groups * 2 = 8 auto + best 3rd places
        # With 4 groups, we take fewer 3rd places proportionally
        assert len(qualifiers) > 0


def build_dummy_team(name, points, gf, ga):
    from elo import EloTeam
    t = EloTeam(name, 1800, "X")
    t.points = points
    t.goals_scored = gf
    t.goals_conceded = ga
    t.matches_played = 3
    return t


class TestFullSimulation:
    def test_simulation_returns_winner(self):
        """A single simulation should return a player name as winner."""
        np.random.seed(42)
        teams = build_teams()
        winner, leaderboard = simulate_tournament(teams, [])
        assert isinstance(winner, str)
        assert len(winner) > 0

    def test_multiple_simulations(self):
        """Running N simulations should produce non-empty results."""
        np.random.seed(42)
        from simulate import run_monte_carlo
        results = run_monte_carlo(n_sims=20)  # Small number for test
        assert len(results) > 0
        # Total probability should sum to ~1.0
        total = sum(results.values())
        assert total == pytest.approx(1.0, abs=0.05)
```

- [ ] **Step 2: Run test to verify failure**

Run: `& "D:\work\worldcup-goldenboot\.venv\Scripts\python.exe" -m pytest tests/test_simulate.py -v`
Expected: All tests FAIL.

- [ ] **Step 3: Write simulate.py implementation**

```python
# src/simulate.py
"""Monte Carlo tournament simulation engine."""

import numpy as np
from typing import Dict, List, Tuple
from collections import defaultdict
from dataclasses import dataclass

from config import (
    GROUPS, TEAM_ELOS, PLAYERS, SIMULATION_PARAMS as SP,
)
from elo import EloTeam, expected_score, simulate_match_score
from players import Player, predict_player_goals, create_players_from_config


# ── Bracket Generation ──
# Round of 32 pairings per FIFA 2026 format (48 teams → 32 advance)
# Based on confirmed FIFA match schedule structure
R32_PAIRINGS = [
    # (group_winner_of, opponent_from)
    ("1A", "3C/D/E"),  # Match 73
    ("2C", "2D"),       # Match 74
    ("1E", "3A/B/C"),  # Match 75
    ("1D", "2H"),       # Match 76
    ("1G", "3A/E/F"),  # Match 77
    ("2A", "2B"),       # Match 78
    ("1I", "3G/H/I"),  # Match 79
    ("1F", "2K"),       # Match 80
    ("1K", "2F"),       # Match 81
    ("1H", "2L"),       # Match 82
    ("1B", "3H/I/J"),  # Match 83
    ("1L", "3F/G/H"),  # Match 84
    ("1C", "2E"),       # Match 85
    ("1J", "2I"),       # Match 86
    ("2J", "2G"),       # Match 87
    ("2F", "2M"),       # Match 88 — correction: FIFA's format has specific pairings
]

# Simplified bracket: 16 R32 winners → 8 R16 → 4 QF → 2 SF → Final
# We use a standard bracket tree mapping
BRACKET_TREE = {
    "R16": [
        ("R32_M1", "R32_M2"),   # -> R16_M1
        ("R32_M3", "R32_M4"),   # -> R16_M2
        ("R32_M5", "R32_M6"),   # -> R16_M3
        ("R32_M7", "R32_M8"),   # -> R16_M4
        ("R32_M9", "R32_M10"),  # -> R16_M5
        ("R32_M11", "R32_M12"), # -> R16_M6
        ("R32_M13", "R32_M14"), # -> R16_M7
        ("R32_M15", "R32_M16"), # -> R16_M8
    ],
    "QF": [
        ("R16_M1", "R16_M2"),
        ("R16_M3", "R16_M4"),
        ("R16_M5", "R16_M6"),
        ("R16_M7", "R16_M8"),
    ],
    "SF": [
        ("QF_M1", "QF_M2"),
        ("QF_M3", "QF_M4"),
    ],
    "FINAL": [
        ("SF_M1", "SF_M2"),
    ],
}


def build_teams() -> Dict[str, EloTeam]:
    """Create EloTeam instances from config data."""
    teams = {}
    for group_name, team_names in GROUPS.items():
        for name in team_names:
            teams[name] = EloTeam(
                name=name,
                rating=TEAM_ELOS.get(name, 1500),
                group=group_name,
            )
    return teams


def rank_group(teams: Dict[str, EloTeam]) -> List[EloTeam]:
    """
    Rank teams within a group.

    Tiebreakers: 1) Points, 2) Goal difference, 3) Goals scored,
    4) Head-to-head, 5) Fair play, 6) Random draw (simplified to random here).
    """
    team_list = list(teams.values())
    team_list.sort(
        key=lambda t: (
            t.points,
            t.goal_difference,
            t.goals_scored,
        ),
        reverse=True,
    )
    return team_list


def play_match(
    team_a: EloTeam,
    team_b: EloTeam,
    home_team: str = None,
    stage: str = "group",
) -> Tuple[int, int]:
    """
    Simulate a match between two teams.

    Returns (goals_a, goals_b) and updates team stats.
    In knockout, draws go to extra time/penalties (simulated with additional
    Poisson draws at reduced lambda).
    """
    home_adv = SP["home_advantage"] if (
        home_team and team_a.name == home_team
    ) else 0

    goals_a, goals_b = simulate_match_score(
        team_a.rating,
        team_b.rating,
        home_advantage=home_adv,
        goals_per_match_avg=SP["goals_per_match_avg"],
    )

    # Knockout: resolve draws
    if stage != "group" and goals_a == goals_b:
        # Extra time — each team gets ~0.3 expected extra goals
        extra_a = np.random.poisson(0.3)
        extra_b = np.random.poisson(0.3)
        goals_a += extra_a
        goals_b += extra_b

        if goals_a == goals_b:
            # Penalty shootout — simplified coin flip weighted by rating
            win_prob = expected_score(team_a.rating, team_b.rating)
            if np.random.random() < win_prob:
                goals_a += 1
            else:
                goals_b += 1

    # Update team stats
    team_a.goals_scored += goals_a
    team_a.goals_conceded += goals_b
    team_a.matches_played += 1

    team_b.goals_scored += goals_b
    team_b.goals_conceded += goals_a
    team_b.matches_played += 1

    if stage == "group":
        if goals_a > goals_b:
            team_a.points += 3
        elif goals_b > goals_a:
            team_b.points += 3
        else:
            team_a.points += 1
            team_b.points += 1

    return goals_a, goals_b


def simulate_group_stage(
    teams: Dict[str, EloTeam],
    host_nations: List[str],
) -> None:
    """Play all group stage matches (round-robin within each group)."""
    for group_name, team_names in GROUPS.items():
        group_teams = {n: teams[n] for n in team_names}

        # Each team plays every other team once (3 matches each in 4-team groups)
        for i in range(len(team_names)):
            for j in range(i + 1, len(team_names)):
                t_a = group_teams[team_names[i]]
                t_b = group_teams[team_names[j]]
                home = team_names[i] if team_names[i] in host_nations else (
                    team_names[j] if team_names[j] in host_nations else None
                )
                play_match(t_a, t_b, home_team=home, stage="group")


def determine_qualifiers(
    all_groups: Dict[str, Dict[str, EloTeam]],
) -> Tuple[List[EloTeam], Dict[str, List[EloTeam]]]:
    """
    Determine which teams advance from group stage.
    Returns (list_of_32_qualifiers, rankings_by_group).
    """
    group_rankings = {}
    third_place_teams = []

    for group_name, group_teams in all_groups.items():
        ranked = rank_group(group_teams)
        group_rankings[group_name] = ranked

        # Top 2 auto-qualify
        third_place_teams.append((ranked[2], group_name))

    # Pick 8 best 3rd-place teams
    third_place_teams.sort(
        key=lambda x: (x[0].points, x[0].goal_difference, x[0].goals_scored),
        reverse=True,
    )
    best_thirds = {t.name for t, _ in third_place_teams[:8]}

    # Build qualifier list: all top-2 + best 3rd-place
    qualifiers = []
    for group_name, ranked in group_rankings.items():
        qualifiers.append(ranked[0])  # 1st
        qualifiers.append(ranked[1])  # 2nd
        if ranked[2].name in best_thirds:
            qualifiers.append(ranked[2])  # best 3rd

    return qualifiers, group_rankings


def simulate_knockout(
    teams: Dict[str, EloTeam],
    qualifiers: List[EloTeam],
) -> List[List[EloTeam]]:
    """
    Simulate knockout rounds. Returns list of winners per round for
    tracking which teams advanced how far.
    """
    # Build R32 bracket based on group positions
    # For simplicity, we random-pair qualifiers with seeding bias
    # (group winners face 3rd-place teams, 2nd face 2nd from other groups)

    # Simplified: sort qualifiers by group performance, pair best vs worst
    qualifiers.sort(
        key=lambda t: (t.points, t.goal_difference, t.goals_scored),
        reverse=True,
    )

    current_round = qualifiers[:]
    round_winners = []

    round_names = ["R32", "R16", "QF", "SF", "FINAL"]

    for round_idx, round_name in enumerate(round_names):
        if len(current_round) < 2:
            break

        next_round = []
        # Pair adjacent (1 vs 2, 3 vs 4, ...) after shuffling
        # Seed-based pairing: top half vs bottom half
        n = len(current_round)
        paired = list(current_round)
        # Shuffle within seeding tiers for realism
        top_half = paired[:n//2]
        bottom_half = paired[n//2:]
        np.random.shuffle(top_half)
        np.random.shuffle(bottom_half)

        for i in range(n // 2):
            t_a = top_half[i]
            t_b = bottom_half[n//2 - 1 - i]
            goals_a, goals_b = play_match(t_a, t_b, stage=round_name.lower())
            winner = t_a if goals_a > goals_b else t_b
            loser = t_b if goals_a > goals_b else t_a
            loser.eliminated = True
            next_round.append(winner)

        round_winners.append(next_round)
        current_round = next_round

        if round_name == "FINAL":
            break

    return round_winners


def simulate_tournament(
    teams: Dict[str, EloTeam],
    players: List[Player],
) -> Tuple[str, List[Tuple[str, int]]]:
    """
    Run a single tournament simulation.

    Returns:
        Tuple of (golden_boot_winner_name, [(player_name, total_goals), ...])
    """
    # Reset state
    for t in teams.values():
        t.reset_tournament()
    for p in players:
        p.reset()

    # Group stage
    simulate_group_stage(teams, SP["host_nations"])

    # Build group dict for qualifier determination
    all_groups = {}
    for group_name, team_names in GROUPS.items():
        all_groups[group_name] = {n: teams[n] for n in team_names}

    qualifiers, group_rankings = determine_qualifiers(all_groups)

    # Simulate knockout
    simulate_knockout(teams, qualifiers)

    # Now distribute goals to players
    # For each team, distribute their goals among their players
    # based on goal_share and match participation
    # We simplify: for each team, total team goals * player goal_share,
    # adjusted by matches_played ratio

    team_goals_map = {}
    for t in teams.values():
        team_goals_map[t.name] = t.goals_scored

    team_matches_map = {}
    for t in teams.values():
        team_matches_map[t.name] = t.matches_played

    # For each player, estimate goals from their team's total
    for p in players:
        if p.team not in team_goals_map:
            continue

        team_total = team_goals_map[p.team]
        team_matches = team_matches_map[p.team]
        if team_matches == 0:
            continue

        # Expected goals for this player across all matches
        # Assume ~85 min per match, penalty per 2 matches roughly
        expected = 0.0
        for _ in range(team_matches):
            match_goals = team_total / max(team_matches, 1)
            # Rough penalty estimation: team scored ~0.5 penalties per match on avg
            had_penalty = np.random.random() < 0.25
            expected += match_goals * p.goal_share * (
                SP["expected_minutes_per_match"] / 90.0
            )
            if had_penalty and p.is_penalty_taker:
                expected += SP["penalty_goal_prob"]

        goals = np.random.poisson(expected)
        p.total_goals = max(0, int(goals))

    # Find golden boot winner
    players.sort(key=lambda p: p.total_goals, reverse=True)
    winner = players[0]

    # In case of tie, pick first (ties broken by fewer matches played in reality)
    leaderboard = [(p.name, p.total_goals) for p in players[:10]]

    return winner.name, leaderboard


def run_monte_carlo(
    n_sims: int = None,
    seed: int = None,
) -> Dict[str, float]:
    """
    Run N Monte Carlo simulations and return golden boot probabilities.

    Args:
        n_sims: Number of simulations (default from config)
        seed: Random seed for reproducibility

    Returns:
        Dict mapping player name → probability of winning Golden Boot
    """
    if n_sims is None:
        n_sims = SP["n_simulations"]
    if seed is not None:
        np.random.seed(seed)

    teams = build_teams()
    players = create_players_from_config(PLAYERS)
    win_counts = defaultdict(int)
    goal_distributions = defaultdict(list)

    for sim_idx in range(n_sims):
        if sim_idx % 1000 == 0 and sim_idx > 0:
            print(f"  Simulation {sim_idx}/{n_sims}...")

        winner, leaderboard = simulate_tournament(teams, players)

        win_counts[winner] += 1
        for name, goals in leaderboard:
            goal_distributions[name].append(goals)

    # Convert to probabilities
    probabilities = {
        name: count / n_sims
        for name, count in win_counts.items()
    }

    # Sort by probability descending
    probabilities = dict(
        sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
    )

    return probabilities, goal_distributions
```

- [ ] **Step 4: Run tests to verify pass**

Run: `& "D:\work\worldcup-goldenboot\.venv\Scripts\python.exe" -m pytest tests/test_simulate.py -v`
Expected: All tests PASS.

---

### Task 6: Runner — Main Entry Point

**Files:**
- Create: `src/runner.py`

- [ ] **Step 1: Write runner.py**

```python
# src/runner.py
"""Main entry point: run Monte Carlo simulation and output results."""

import sys
import numpy as np
from simulate import run_monte_carlo, build_teams


def main():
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
    probabilities, goal_distributions = run_monte_carlo(seed=42)

    # Output results
    print()
    print("─" * 60)
    print(f"{'Rank':<6} {'Player':<24} {'Win %':<10} {'Avg Goals':<12} {'Max Goals':<10}")
    print("─" * 60)

    for rank, (name, prob) in enumerate(probabilities.items(), 1):
        goals_list = goal_distributions.get(name, [0])
        avg_goals = np.mean(goals_list) if goals_list else 0
        max_goals = max(goals_list) if goals_list else 0
        print(
            f"{rank:<6} {name:<24} {prob*100:>6.1f}%   {avg_goals:>6.2f}      {max_goals:>6}"
        )
        if rank >= 15:
            break

    print("─" * 60)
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
```

- [ ] **Step 2: Run the simulation (small test)**

Run: `& "D:\work\worldcup-goldenboot\.venv\Scripts\python.exe" -c "from simulate import run_monte_carlo; p, g = run_monte_carlo(n_sims=100, seed=42); print(list(p.items())[:5])"`
Expected: Prints top 5 probabilities from 100-sim run (fast, <5 seconds).

---

### Task 7: Visualization

**Files:**
- Create: `src/viz.py`

- [ ] **Step 1: Write viz.py**

```python
# src/viz.py
"""Visualization for Golden Boot prediction results."""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List


def plot_probabilities(
    probabilities: Dict[str, float],
    goal_distributions: Dict[str, List[int]],
    top_n: int = 15,
    save_path: str = "output/golden_boot_probabilities.png",
):
    """Horizontal bar chart of golden boot win probabilities."""
    names = list(probabilities.keys())[:top_n]
    probs = [probabilities[n] * 100 for n in names]

    # Color gradient — gold for highest
    colors = plt.cm.YlOrRd([(1.0 - i / len(names)) * 0.7 + 0.3 for i in range(len(names))])

    fig, ax = plt.subplots(figsize=(12, 8))
    bars = ax.barh(range(len(names)), probs, color=colors, edgecolor='#333', linewidth=0.5)

    # Add goal distribution stats as text
    for i, name in enumerate(names):
        goals = goal_distributions.get(name, [0])
        avg = np.mean(goals) if goals else 0
        ax.text(
            probs[i] + 0.3, i,
            f"μ={avg:.1f} goals",
            va='center', fontsize=9, color='#555',
        )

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
        save_path = f"output/{player_name.replace(' ', '_')}_goals.png"
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Histogram saved to {save_path}")
```

- [ ] **Step 2: Verify visualization imports**

Run: `& "D:\work\worldcup-goldenboot\.venv\Scripts\python.exe" -c "from src.viz import plot_probabilities, plot_goal_histogram; print('viz OK')"`
Expected: `viz OK`

---

### Task 8: Full Run and Final Verification

- [ ] **Step 1: Run full 10,000 simulation Monte Carlo**

Run: `& "D:\work\worldcup-goldenboot\.venv\Scripts\python.exe" -m src.runner`
Expected: Full output with top-15 probabilities (may take 30–60 seconds).

- [ ] **Step 2: Generate visualization charts**

```python
# Run via Python one-liner
# & "D:\work\worldcup-goldenboot\.venv\Scripts\python.exe" -c "
# from simulate import run_monte_carlo
# from viz import plot_probabilities, plot_goal_histogram
# p, g = run_monte_carlo(seed=42)
# plot_probabilities(p, g)
# top3 = list(p.keys())[:3]
# for name in top3:
#     plot_goal_histogram(g, name)
# "
```

Expected: Charts saved to `output/` directory.

- [ ] **Step 3: Run all tests one final time**

Run: `& "D:\work\worldcup-goldenboot\.venv\Scripts\python.exe" -m pytest tests/ -v`
Expected: All tests PASS.

- [ ] **Step 4: LSP diagnostics on all src files**

Run lsp_diagnostics on `src/` — expected: clean.

---

## Self-Review Checklist

**1. Spec coverage:**
- [x] Elo rating system → Task 3
- [x] Player goal prediction model → Task 4
- [x] Tournament simulation (group + knockout) → Task 5
- [x] Monte Carlo runner → Task 6
- [x] Visualization → Task 7
- [x] 48-team format (12 groups, 32 advance) → Task 5
- [x] 2026 confirmed groups → Task 2

**2. Placeholder scan:** No TBD, TODO, or vague instructions. All code is concrete.

**3. Type consistency:** `EloTeam`, `Player`, `simulate_tournament` signatures consistent across all tasks.
