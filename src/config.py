# src/config.py
"""Static configuration for the 2026 World Cup simulation."""

from typing import List, Dict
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
    "Mexico": 1875, "Canada": 1788, "USA": 1726,
    "Brazil": 1991, "Germany": 1932, "Netherlands": 1948,
    "Belgium": 1894, "Spain": 2157, "France": 2063,
    "Argentina": 2115, "Portugal": 1986, "England": 2021,
    # Pot 2
    "South Korea": 1758, "Switzerland": 1891, "Morocco": 1827,
    "Paraguay": 1834, "Ecuador": 1938, "Japan": 1906,
    "Iran": 1772, "Uruguay": 1892, "Senegal": 1860,
    "Austria": 1830, "Colombia": 1982, "Croatia": 1912,
    # Pot 3
    "South Africa": 1517, "Qatar": 1421, "Scotland": 1350,
    "Australia": 1777, "Ivory Coast": 1695, "Tunisia": 1628,
    "Egypt": 1696, "Saudi Arabia": 1576, "Norway": 1914,
    "Algeria": 1760, "Uzbekistan": 1714, "Panama": 1730,
    # Pot 4 (including playoff winners)
    "Czechia": 1740, "Bosnia and Herzegovina": 1595,
    "Haiti": 1548, "Türkiye": 1911, "Curaçao": 1434,
    "Sweden": 1712, "New Zealand": 1562, "Cape Verde": 1578,
    "Iraq": 1607, "Jordan": 1680, "DR Congo": 1652,
    "Ghana": 1510,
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

# ── Top Golden Boot Candidates ──
PLAYERS: List[Dict[str, object]] = [
    {"name": "Kylian Mbappé",        "team": "France",      "goals_per_90": 0.57, "goal_share": 0.43, "is_penalty_taker": True},
    {"name": "Erling Haaland",        "team": "Norway",      "goals_per_90": 1.10, "goal_share": 0.42, "is_penalty_taker": True},
    {"name": "Vinicius Jr",          "team": "Brazil",      "goals_per_90": 0.18, "goal_share": 0.16, "is_penalty_taker": False},
    {"name": "Harry Kane",            "team": "England",     "goals_per_90": 0.70, "goal_share": 0.35, "is_penalty_taker": True},
    {"name": "Lautaro Martínez",      "team": "Argentina",   "goals_per_90": 0.49, "goal_share": 0.25, "is_penalty_taker": False},
    {"name": "Julián Álvarez",        "team": "Argentina",   "goals_per_90": 0.27, "goal_share": 0.19, "is_penalty_taker": False},
    {"name": "Lamine Yamal",         "team": "Spain",       "goals_per_90": 0.24, "goal_share": 0.12, "is_penalty_taker": False},
    {"name": "Álvaro Morata",        "team": "Spain",       "goals_per_90": 0.43, "goal_share": 0.20, "is_penalty_taker": True},
    {"name": "Rodrygo",              "team": "Brazil",      "goals_per_90": 0.24, "goal_share": 0.09, "is_penalty_taker": False},
    {"name": "Raphinha",             "team": "Brazil",      "goals_per_90": 0.29, "goal_share": 0.15, "is_penalty_taker": False},
    {"name": "Jamal Musiala",        "team": "Germany",     "goals_per_90": 0.21, "goal_share": 0.15, "is_penalty_taker": False},
    {"name": "Kai Havertz",          "team": "Germany",     "goals_per_90": 0.38, "goal_share": 0.17, "is_penalty_taker": True},
    {"name": "Memphis Depay",        "team": "Netherlands", "goals_per_90": 0.50, "goal_share": 0.17, "is_penalty_taker": True},
    {"name": "Cody Gakpo",           "team": "Netherlands", "goals_per_90": 0.42, "goal_share": 0.12, "is_penalty_taker": False},
    {"name": "Cristiano Ronaldo",    "team": "Portugal",    "goals_per_90": 0.60, "goal_share": 0.35, "is_penalty_taker": True},
    {"name": "Rafael Leão",          "team": "Portugal",    "goals_per_90": 0.12, "goal_share": 0.14, "is_penalty_taker": False},
    {"name": "Mohamed Salah",        "team": "Egypt",       "goals_per_90": 0.58, "goal_share": 0.30, "is_penalty_taker": True},
    {"name": "Heung-min Son",        "team": "South Korea", "goals_per_90": 0.39, "goal_share": 0.20, "is_penalty_taker": True},
    {"name": "Luis Díaz",            "team": "Colombia",    "goals_per_90": 0.30, "goal_share": 0.20, "is_penalty_taker": False},
    {"name": "Darwin Núñez",         "team": "Uruguay",     "goals_per_90": 0.34, "goal_share": 0.19, "is_penalty_taker": False},
    {"name": "Alexander Isak",       "team": "Sweden",      "goals_per_90": 0.29, "goal_share": 0.11, "is_penalty_taker": True},
    {"name": "Christian Pulisic",    "team": "USA",         "goals_per_90": 0.38, "goal_share": 0.15, "is_penalty_taker": True},
    {"name": "Jonathan David",       "team": "Canada",      "goals_per_90": 0.51, "goal_share": 0.09, "is_penalty_taker": True},
]

# ── Player Ages (as of June 2026) for age-based goal rate decay ──
# Age decay: goals_per_90 *= decay_factor where decay:
#   < 30: 1.00, 30-32: 0.95, 33-34: 0.88, 35-36: 0.80, 37+: 0.70
PLAYER_AGES: Dict[str, int] = {
    "Kylian Mbappé": 27, "Erling Haaland": 25, "Vinicius Jr": 25,
    "Harry Kane": 32, "Lautaro Martínez": 28, "Julián Álvarez": 26,
    "Lamine Yamal": 18, "Álvaro Morata": 33, "Rodrygo": 25,
    "Raphinha": 29, "Jamal Musiala": 23, "Kai Havertz": 27,
    "Memphis Depay": 32, "Cody Gakpo": 27, "Cristiano Ronaldo": 41,
    "Rafael Leão": 27, "Mohamed Salah": 34, "Heung-min Son": 33,
    "Luis Díaz": 29, "Darwin Núñez": 26, "Alexander Isak": 26,
    "Christian Pulisic": 27, "Jonathan David": 26,
}

# ── Top Golden Glove Candidates ──
# is_first_choice: True = undisputed starter, False = backup/competition
GOALKEEPERS: List[Dict[str, object]] = [
    # Title contenders
    {"name": "Mike Maignan",           "team": "France",     "is_first_choice": True},
    {"name": "Jordan Pickford",        "team": "England",    "is_first_choice": True},
    {"name": "Diogo Costa",            "team": "Portugal",   "is_first_choice": True},
    {"name": "Unai Simón",             "team": "Spain",      "is_first_choice": True},
    {"name": "Emiliano Martínez",      "team": "Argentina",  "is_first_choice": True},
    {"name": "Alisson",                "team": "Brazil",     "is_first_choice": True},
    {"name": "Manuel Neuer",           "team": "Germany",    "is_first_choice": True},
    {"name": "Bart Verbruggen",        "team": "Netherlands","is_first_choice": True},
    {"name": "Thibaut Courtois",       "team": "Belgium",    "is_first_choice": True},
    # Dark horses
    {"name": "Yassine Bounou",         "team": "Morocco",    "is_first_choice": True},
    {"name": "Guillaume Restes",       "team": "France",     "is_first_choice": False},
    {"name": "Aaron Ramsdale",         "team": "England",    "is_first_choice": False},
    {"name": "Ørjan Nyland",           "team": "Norway",     "is_first_choice": True},
    {"name": "Sergio Rochet",          "team": "Uruguay",    "is_first_choice": True},
    {"name": "Matt Turner",            "team": "USA",        "is_first_choice": True},
    {"name": "Milan Borjan",           "team": "Canada",     "is_first_choice": True},
    {"name": "Mohamed El Shenawy",     "team": "Egypt",      "is_first_choice": True},
    {"name": "Dominik Livakovic",      "team": "Croatia",    "is_first_choice": True},
    {"name": "Camillo Vargas",         "team": "Colombia",   "is_first_choice": True},
    {"name": "Kim Seung-gyu",          "team": "South Korea","is_first_choice": True},
]

# ── Simulation Parameters ──
SIMULATION_PARAMS: Dict[str, object] = {
    "n_simulations": 10_000,
    "home_advantage": 50,
    "host_nations": ["Mexico", "Canada", "USA"],
    "goals_per_match_avg": 2.65,
    "penalty_goal_prob": 0.78,
    "expected_minutes_per_match": 85,
    "knockout_scoring_factor": 0.83,  # Knockout goals ≈ 83% of group stage (~2.2 vs 2.65)
}
