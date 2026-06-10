# src/simulate.py
"""Monte Carlo tournament simulation engine."""

import numpy as np
from typing import Dict, List, Tuple
from collections import defaultdict

from config import (
    GROUPS, TEAM_ELOS, PLAYERS, PLAYER_AGES, GOALKEEPERS, SIMULATION_PARAMS as SP,
)
from elo import EloTeam, expected_score, simulate_match_score
from players import Player, Goalkeeper, predict_player_goals, create_players_from_config, create_goalkeepers_from_config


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
    """Rank teams within a group by points, GD, goals scored."""
    team_list = list(teams.values())
    team_list.sort(
        key=lambda t: (t.points, t.goal_difference, t.goals_scored),
        reverse=True,
    )
    return team_list


def play_match(
    team_a: EloTeam,
    team_b: EloTeam,
    home_team: str = None,
    stage: str = "group",
) -> Tuple[int, int]:
    """Simulate a match between two teams. Returns (goals_a, goals_b)."""
    home_adv = 0
    if home_team:
        if team_a.name == home_team:
            home_adv = SP["home_advantage"]
        elif team_b.name == home_team:
            home_adv = -SP["home_advantage"]

    # Apply stage-based scoring: knockout matches have fewer goals
    stage_factor = SP["knockout_scoring_factor"] if stage != "group" else 1.0
    goals_a, goals_b = simulate_match_score(
        team_a.rating, team_b.rating,
        home_advantage=home_adv,
        goals_per_match_avg=SP["goals_per_match_avg"] * stage_factor,
    )

    # Knockout: resolve draws via extra time + penalties
    if stage != "group" and goals_a == goals_b:
        extra_a = np.random.poisson(0.3)
        extra_b = np.random.poisson(0.3)
        goals_a += extra_a
        goals_b += extra_b
        if goals_a == goals_b:
            win_prob = expected_score(team_a.rating, team_b.rating)
            if np.random.random() < win_prob:
                goals_a += 1
            else:
                goals_b += 1

    # Update stats
    team_a.goals_scored += goals_a
    team_a.goals_conceded += goals_b
    team_a.matches_played += 1
    if goals_b == 0:
        team_a.clean_sheet_matches += 1

    team_b.goals_scored += goals_b
    team_b.goals_conceded += goals_a
    team_b.matches_played += 1
    if goals_a == 0:
        team_b.clean_sheet_matches += 1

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
    """Determine which 32 teams advance from 12 groups."""
    group_rankings = {}
    third_place_teams = []

    for group_name, group_teams in all_groups.items():
        ranked = rank_group(group_teams)
        group_rankings[group_name] = ranked
        third_place_teams.append((ranked[2], group_name))

    # Pick 8 best 3rd-place teams
    third_place_teams.sort(
        key=lambda x: (x[0].points, x[0].goal_difference, x[0].goals_scored),
        reverse=True,
    )
    best_thirds = {t.name for t, _ in third_place_teams[:8]}

    qualifiers = []
    for group_name, ranked in group_rankings.items():
        qualifiers.append(ranked[0])
        qualifiers.append(ranked[1])
        if ranked[2].name in best_thirds:
            qualifiers.append(ranked[2])

    return qualifiers, group_rankings


def _get_best_third_from_groups(
    group_rankings: Dict[str, List[EloTeam]],
    candidate_groups: List[str],
) -> EloTeam:
    """Get the best-performing 3rd-place team from specified groups."""
    candidates = []
    for g in candidate_groups:
        if g in group_rankings:
            candidates.append(group_rankings[g][2])  # index 2 = 3rd place
    candidates.sort(
        key=lambda t: (t.points, t.goal_difference, t.goals_scored),
        reverse=True,
    )
    return candidates[0] if candidates else None


def simulate_knockout(
    teams: Dict[str, EloTeam],
    qualifiers: List[EloTeam],
    group_rankings: Dict[str, List[EloTeam]],
) -> None:
    """Simulate knockout rounds using fixed FIFA 2026 bracket."""

    # Build lookup: group_name -> {1: winner, 2: runner-up}
    group_pos = {}
    for g, ranked in group_rankings.items():
        group_pos[g] = {1: ranked[0], 2: ranked[1], 3: ranked[2]}

    # ── Round of 32 ──
    r32_matches = []

    # M73: Runner-up A vs Runner-up B
    r32_matches.append((group_pos["A"][2], group_pos["B"][2], "M73"))
    # M74: Winner E vs Best 3rd A/B/C/D/F
    r32_matches.append((group_pos["E"][1], _get_best_third_from_groups(group_rankings, ["A","B","C","D","F"]), "M74"))
    # M75: Winner F vs Runner-up C
    r32_matches.append((group_pos["F"][1], group_pos["C"][2], "M75"))
    # M76: Winner C vs Runner-up F
    r32_matches.append((group_pos["C"][1], group_pos["F"][2], "M76"))
    # M77: Winner I vs Best 3rd C/D/F/G/H
    r32_matches.append((group_pos["I"][1], _get_best_third_from_groups(group_rankings, ["C","D","F","G","H"]), "M77"))
    # M78: Runner-up E vs Runner-up I
    r32_matches.append((group_pos["E"][2], group_pos["I"][2], "M78"))
    # M79: Winner A vs Best 3rd C/E/F/H/I
    r32_matches.append((group_pos["A"][1], _get_best_third_from_groups(group_rankings, ["C","E","F","H","I"]), "M79"))
    # M80: Winner L vs Best 3rd E/H/I/J/K
    r32_matches.append((group_pos["L"][1], _get_best_third_from_groups(group_rankings, ["E","H","I","J","K"]), "M80"))
    # M81: Winner D vs Best 3rd B/E/F/I/J
    r32_matches.append((group_pos["D"][1], _get_best_third_from_groups(group_rankings, ["B","E","F","I","J"]), "M81"))
    # M82: Winner G vs Best 3rd A/E/H/I/J
    r32_matches.append((group_pos["G"][1], _get_best_third_from_groups(group_rankings, ["A","E","H","I","J"]), "M82"))
    # M83: Runner-up K vs Runner-up L
    r32_matches.append((group_pos["K"][2], group_pos["L"][2], "M83"))
    # M84: Winner H vs Runner-up J
    r32_matches.append((group_pos["H"][1], group_pos["J"][2], "M84"))
    # M85: Winner B vs Best 3rd E/F/G/I/J
    r32_matches.append((group_pos["B"][1], _get_best_third_from_groups(group_rankings, ["E","F","G","I","J"]), "M85"))
    # M86: Winner J vs Runner-up H
    r32_matches.append((group_pos["J"][1], group_pos["H"][2], "M86"))
    # M87: Winner K vs Best 3rd D/E/I/J/L
    r32_matches.append((group_pos["K"][1], _get_best_third_from_groups(group_rankings, ["D","E","I","J","L"]), "M87"))
    # M88: Runner-up D vs Runner-up G
    r32_matches.append((group_pos["D"][2], group_pos["G"][2], "M88"))

    # Play R32 matches
    r32_winners = []
    for t_a, t_b, label in r32_matches:
        if t_a is None or t_b is None:
            continue
        goals_a, goals_b = play_match(t_a, t_b, stage="r32")
        winner = t_a if goals_a > goals_b else t_b
        loser = t_b if goals_a > goals_b else t_a
        loser.eliminated = True
        r32_winners.append(winner)

    if len(r32_winners) < 16:
        return  # Not enough winners

    # ── Round of 16 (fixed bracket) ──
    r16 = [
        (r32_winners[0], r32_winners[2]),   # M89: W73 vs W75
        (r32_winners[1], r32_winners[3]),   # M90: W74 vs W77
        (r32_winners[4], r32_winners[5]),   # M91: W76 vs W78
        (r32_winners[6], r32_winners[7]),   # M92: W79 vs W80
        (r32_winners[10], r32_winners[11]), # M93: W83 vs W84
        (r32_winners[8], r32_winners[9]),   # M94: W81 vs W82
        (r32_winners[13], r32_winners[15]), # M95: W86 vs W88
        (r32_winners[12], r32_winners[14]), # M96: W85 vs W87
    ]

    r16_winners = []
    for t_a, t_b in r16:
        goals_a, goals_b = play_match(t_a, t_b, stage="r16")
        winner = t_a if goals_a > goals_b else t_b
        loser = t_b if goals_a > goals_b else t_a
        loser.eliminated = True
        r16_winners.append(winner)

    # ── Quarterfinals ──
    qf = [
        (r16_winners[0], r16_winners[1]),  # M97
        (r16_winners[4], r16_winners[5]),  # M98
        (r16_winners[2], r16_winners[3]),  # M99
        (r16_winners[6], r16_winners[7]),  # M100
    ]

    qf_winners = []
    for t_a, t_b in qf:
        goals_a, goals_b = play_match(t_a, t_b, stage="qf")
        winner = t_a if goals_a > goals_b else t_b
        loser = t_b if goals_a > goals_b else t_a
        loser.eliminated = True
        qf_winners.append(winner)

    # ── Semifinals ──
    sf = [
        (qf_winners[0], qf_winners[1]),  # M101
        (qf_winners[2], qf_winners[3]),  # M102
    ]

    sf_winners = []
    sf_losers = []
    for t_a, t_b in sf:
        goals_a, goals_b = play_match(t_a, t_b, stage="sf")
        winner = t_a if goals_a > goals_b else t_b
        loser = t_b if goals_a > goals_b else t_a
        loser.eliminated = True
        sf_winners.append(winner)
        sf_losers.append(loser)

    # ── Third place match ──
    play_match(sf_losers[0], sf_losers[1], stage="third")

    # ── Final ──
    play_match(sf_winners[0], sf_winners[1], stage="final")


def simulate_tournament(
    teams: Dict[str, EloTeam],
    players: List[Player],
    goalkeepers: List = None,
) -> Tuple[str, List[Tuple[str, int]]]:
    """Run a single tournament simulation. Returns (winner_name, leaderboard)."""
    for t in teams.values():
        t.reset_tournament()
    for p in players:
        p.reset()
    if goalkeepers:
        for gk in goalkeepers:
            gk.clean_sheets = 0
            # Do NOT reset tournaments_won — it accumulates across simulations

    simulate_group_stage(teams, SP["host_nations"])

    all_groups = {}
    for group_name, team_names in GROUPS.items():
        all_groups[group_name] = {n: teams[n] for n in team_names}

    qualifiers, group_rankings = determine_qualifiers(all_groups)
    simulate_knockout(teams, qualifiers, group_rankings)

    # Distribute goals to players based on team performance
    for p in players:
        if p.team not in teams:
            continue
        team = teams[p.team]
        if team.matches_played == 0:
            continue

        # Age decay factor
        age = PLAYER_AGES.get(p.name, 28)
        if age < 30:
            age_factor = 1.00
        elif age <= 32:
            age_factor = 0.95
        elif age <= 34:
            age_factor = 0.88
        elif age <= 36:
            age_factor = 0.80
        else:
            age_factor = 0.70

        # Use scraped goals_per_90 as base rate, apply age decay
        base_rate = p.goals_per_90 * age_factor

        expected = 0.0
        for _ in range(team.matches_played):
            had_penalty = np.random.random() < 0.25
            expected += base_rate * (SP["expected_minutes_per_match"] / 90.0)
            if had_penalty and p.is_penalty_taker:
                expected += SP["penalty_goal_prob"]

        goals = np.random.poisson(expected)
        p.total_goals = max(0, int(goals))

    # Distribute clean sheets to goalkeepers based on team defensive performance
    if goalkeepers:
        for gk in goalkeepers:
            if gk.team not in teams:
                continue
            team = teams[gk.team]
            if team.matches_played == 0:
                continue
            if not gk.is_first_choice:
                # Backup GKs only get clean sheets if starter is injured (rare)
                # For simplicity: 10% chance per match for backups
                gk.clean_sheets = max(0, np.random.binomial(team.clean_sheet_matches, 0.1))
            else:
                gk.clean_sheets = team.clean_sheet_matches

    # Guard: empty players list
    if not players:
        return "N/A", []

    players.sort(key=lambda p: p.total_goals, reverse=True)
    winner = players[0]
    leaderboard = [(p.name, p.total_goals) for p in players[:10]]

    return winner.name, leaderboard


def run_monte_carlo(
    n_sims: int = None,
    seed: int = None,
) -> Dict[str, float]:
    """Run N simulations, return golden boot win probabilities."""
    if n_sims is None:
        n_sims = SP["n_simulations"]
    if seed is not None:
        np.random.seed(seed)

    teams = build_teams()
    players = create_players_from_config(PLAYERS)
    win_counts = defaultdict(int)

    for sim_idx in range(n_sims):
        if sim_idx % 1000 == 0 and sim_idx > 0:
            print(f"  Simulation {sim_idx}/{n_sims}...")

        winner, _ = simulate_tournament(teams, players)
        win_counts[winner] += 1

    probabilities = {
        name: count / n_sims
        for name, count in win_counts.items()
    }
    probabilities = dict(
        sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
    )

    return probabilities


def run_monte_carlo_glove(
    n_sims: int = None,
    seed: int = None,
) -> Dict[str, float]:
    """Run N simulations, return Golden Glove win probabilities."""
    if n_sims is None:
        n_sims = SP["n_simulations"]
    if seed is not None:
        np.random.seed(seed)

    teams = build_teams()
    players = create_players_from_config(PLAYERS)
    goalkeepers = create_goalkeepers_from_config(GOALKEEPERS)
    win_counts = defaultdict(int)

    for sim_idx in range(n_sims):
        if sim_idx % 1000 == 0 and sim_idx > 0:
            print(f"  Simulation {sim_idx}/{n_sims}...")

        simulate_tournament(teams, players, goalkeepers)

        # Find goalkeeper with most clean sheets
        best_gk = None
        best_cs = -1
        for gk in goalkeepers:
            if gk.is_first_choice and gk.clean_sheets > best_cs:
                best_cs = gk.clean_sheets
                best_gk = gk.name
        if best_gk:
            win_counts[best_gk] += 1
            for gk in goalkeepers:
                if gk.name == best_gk:
                    gk.tournaments_won += 1

    probabilities = {
        name: count / n_sims
        for name, count in win_counts.items()
    }
    probabilities = dict(
        sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
    )

    return probabilities
