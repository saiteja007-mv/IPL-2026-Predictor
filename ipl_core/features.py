"""Feature helpers and impact-player strength (moved verbatim from streamlit_app.py)."""
import numpy as np
import pandas as pd

from .constants import HOME_GROUNDS, SECONDARY_GROUNDS
from .names import get_player_stats


def normalize_team(name, alias_map):
    if pd.isna(name):
        return name
    return alias_map.get(name.strip().lower(), name.strip())


def get_team_form(team, match_history, n=5):
    team_matches = [m for m in match_history if m["team1"] == team or m["team2"] == team]
    recent = team_matches[-n:]
    if not recent:
        return 0.5
    return sum(1 for m in recent if m["winner"] == team) / len(recent)


def get_h2h(team1, team2, match_history):
    h2h = [
        m for m in match_history
        if (m["team1"] == team1 and m["team2"] == team2)
        or (m["team1"] == team2 and m["team2"] == team1)
    ]
    if not h2h:
        return 0.5, 0, 0
    t1_wins = sum(1 for m in h2h if m["winner"] == team1)
    t2_wins = len(h2h) - t1_wins
    return t1_wins / len(h2h), t1_wins, t2_wins


def get_venue_stats(team, venue, match_history, aliases=None):
    if aliases is None:
        venue_matches = [m for m in match_history if m["venue"] == venue]
    else:
        venue_matches = [m for m in match_history if m["venue"] in aliases]

    team_venue = [m for m in venue_matches if m["team1"] == team or m["team2"] == team]
    team_venue_wr = sum(1 for m in team_venue if m["winner"] == team) / len(team_venue) if team_venue else 0.5

    if venue_matches:
        bat_first_wins = sum(
            1 for m in venue_matches
            if (m["toss_decision"] == "bat" and m["toss_winner"] == m["winner"])
            or (m["toss_decision"] == "field" and m["toss_winner"] != m["winner"])
        )
        bat_first_pct = bat_first_wins / len(venue_matches)
    else:
        bat_first_pct = 0.5

    return team_venue_wr, bat_first_pct


def is_home(team, venue):
    home = HOME_GROUNDS.get(team, "")
    secondary = SECONDARY_GROUNDS.get(team, "")
    venue_l = venue.lower()
    if home and home.lower() in venue_l:
        return 1
    if secondary and secondary.lower() in venue_l:
        return 1
    return 0


def team_bats_first(team_code, toss_winner_code, toss_decision):
    """Return True if this team is projected to bat first."""
    if toss_winner_code == team_code:
        return toss_decision == "bat"
    return toss_decision == "field"


def summarize_lineup_stats(stats_list):
    """Collapse a list of player stats into model-ready lineup averages."""
    return {
        "batting_sr": float(np.mean([s["batting_sr"] for s in stats_list])),
        "bowling_econ": float(np.mean([s["bowling_econ"] for s in stats_list])),
        "experience": float(np.mean([s["experience"] for s in stats_list])),
        "avg_runs": float(np.mean([s["avg_runs"] for s in stats_list])),
    }


def batting_score(stats):
    """Simple batting composite used to judge impact-batter upgrades."""
    return float(stats["avg_runs"]) + (float(stats["batting_sr"]) / 10.0)


def bowling_score(stats):
    """
    Bowling composite used to judge impact-bowler upgrades.
    Non-bowlers are intentionally penalized so batting-only players are the
    most likely outgoing option when a team brings in a specialist bowler.
    """
    bowling_innings = float(stats.get("bowling_innings", 0) or 0)
    balls_bowled = float(stats.get("balls_bowled", 0) or 0)
    if bowling_innings <= 0 and balls_bowled <= 0:
        return -5.0

    econ = float(stats["bowling_econ"]) if stats["bowling_econ"] > 0 else 9.5
    sample_bonus = min(balls_bowled / 120.0, 1.0) + min(bowling_innings / 10.0, 1.0) * 0.25
    return (10.5 - econ) + sample_bonus


def apply_impact_substitution(team_xi, impact_player, phase, ipl_stats, lifetime_stats):
    """
    Model the most likely one-for-one impact swap for either batting or bowling.
    The model features stay unchanged; we only update the effective lineup stats
    for the innings where the impact substitute is most likely to matter.
    """
    base_names = list(team_xi)
    base_stats = [get_player_stats(p, ipl_stats, lifetime_stats) for p in base_names]
    baseline = summarize_lineup_stats(base_stats)

    phase_result = {
        "stats": baseline,
        "used": False,
        "impact_player": impact_player,
        "replaced_player": None,
        "score_gain": 0.0,
        "phase": phase,
    }

    if not impact_player or len(base_names) != 11:
        return phase_result

    impact_stats = get_player_stats(impact_player, ipl_stats, lifetime_stats)

    if phase == "batting":
        scores = [batting_score(s) for s in base_stats]
        candidate_score = batting_score(impact_stats)
    else:
        scores = [bowling_score(s) for s in base_stats]
        candidate_score = bowling_score(impact_stats)

    replace_idx = int(np.argmin(scores))
    replaced_score = scores[replace_idx]

    if candidate_score <= replaced_score:
        return phase_result

    phase_stats = list(base_stats)
    phase_stats[replace_idx] = impact_stats

    phase_result.update({
        "stats": summarize_lineup_stats(phase_stats),
        "used": True,
        "replaced_player": base_names[replace_idx],
        "score_gain": float(candidate_score - replaced_score),
    })
    return phase_result


def build_effective_team_strength(team_xi, impact_player, bats_first, ipl_stats, lifetime_stats):
    """
    IPL impact player rule approximation:
    - team batting first is more likely to bring in a bowler while defending
    - team chasing is more likely to bring in a batter for the chase
    """
    base_stats = [get_player_stats(p, ipl_stats, lifetime_stats) for p in team_xi]
    baseline = summarize_lineup_stats(base_stats)

    batting_phase = {
        "stats": baseline,
        "used": False,
        "impact_player": impact_player,
        "replaced_player": None,
        "score_gain": 0.0,
        "phase": "batting",
    }
    bowling_phase = {
        "stats": baseline,
        "used": False,
        "impact_player": impact_player,
        "replaced_player": None,
        "score_gain": 0.0,
        "phase": "bowling",
    }

    primary_phase = "bowling" if bats_first else "batting"
    primary_result = apply_impact_substitution(team_xi, impact_player, primary_phase, ipl_stats, lifetime_stats)
    if primary_phase == "batting":
        batting_phase = primary_result
    else:
        bowling_phase = primary_result

    effective = {
        "batting_sr": batting_phase["stats"]["batting_sr"],
        "bowling_econ": bowling_phase["stats"]["bowling_econ"],
        "experience": float(np.mean([
            batting_phase["stats"]["experience"],
            bowling_phase["stats"]["experience"],
        ])),
        "avg_runs": batting_phase["stats"]["avg_runs"],
    }

    profile = {
        "impact_player": impact_player,
        "used": batting_phase["used"] or bowling_phase["used"],
        "strategy": "bowling" if bats_first else "batting",
        "baseline": baseline,
        "effective": effective,
        "batting_phase": batting_phase,
        "bowling_phase": bowling_phase,
    }
    return effective, profile
