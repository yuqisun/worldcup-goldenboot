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
