"""IPL 2026 points table with NRR (moved verbatim from streamlit_app.py; scores path takes a root)."""
import json
from pathlib import Path

import pandas as pd

from .constants import TEAM_SHORT
from .paths import DATA_ROOT

# Reverse lookup + lowercase variants for fuzzy inning name resolution
_TEAM_RESOLVE = {}
for full, code in TEAM_SHORT.items():
    _TEAM_RESOLVE[full] = code
    _TEAM_RESOLVE[full.lower()] = code
    _TEAM_RESOLVE[code] = code
    _TEAM_RESOLVE[code.lower()] = code


def _resolve_inning_team(inning_name: str, team1: str, team2: str) -> str:
    """Resolve possibly corrupted inning team name to a canonical code."""
    name = inning_name.strip()
    # Direct lookup
    if name in _TEAM_RESOLVE:
        return _TEAM_RESOLVE[name]
    # Try lowercase
    nl = name.lower()
    if nl in _TEAM_RESOLVE:
        return _TEAM_RESOLVE[nl]
    # Fuzzy: check if team1 or team2 name is contained in the inning name
    t1_code = TEAM_SHORT.get(team1, team1)
    t2_code = TEAM_SHORT.get(team2, team2)
    if team1.lower() in nl or t1_code.lower() in nl:
        return t1_code
    if team2.lower() in nl or t2_code.lower() in nl:
        return t2_code
    return name


def _overs_to_decimal(overs) -> float:
    """Convert cricket overs (e.g. 18.4) to decimal overs (18.667)."""
    if not isinstance(overs, (int, float)) or overs <= 0:
        return 0.0
    full = int(overs)
    balls = round((overs - full) * 10)
    return full + balls / 6


def build_points_table(root: Path = DATA_ROOT) -> pd.DataFrame:
    """Build IPL 2026 points table from scores JSON with proper NRR."""
    scores_path = Path(root) / "Datasets/ipl_2026_scores.json"
    if not scores_path.exists():
        return pd.DataFrame()

    with open(scores_path) as f:
        matches = json.load(f)

    if not matches:
        return pd.DataFrame()

    teams = {}
    for code in ["RCB", "MI", "CSK", "DC", "KKR", "SRH", "RR", "PK", "LSG", "GT"]:
        teams[code] = {
            "M": 0, "W": 0, "L": 0, "NR": 0, "Pts": 0,
            "runs_for": 0, "overs_for": 0.0,
            "runs_against": 0, "overs_against": 0.0,
        }

    for match in matches:
        t1_full = match.get("team1", "")
        t2_full = match.get("team2", "")
        winner_full = match.get("winner", "")
        t1 = TEAM_SHORT.get(t1_full, t1_full)
        t2 = TEAM_SHORT.get(t2_full, t2_full)
        w_code = TEAM_SHORT.get(winner_full, winner_full)

        if t1 not in teams or t2 not in teams:
            continue

        teams[t1]["M"] += 1
        teams[t2]["M"] += 1

        if w_code == t1:
            teams[t1]["W"] += 1
            teams[t1]["Pts"] += 2
            teams[t2]["L"] += 1
        elif w_code == t2:
            teams[t2]["W"] += 1
            teams[t2]["Pts"] += 2
            teams[t1]["L"] += 1
        else:
            teams[t1]["NR"] += 1
            teams[t2]["NR"] += 1
            teams[t1]["Pts"] += 1
            teams[t2]["Pts"] += 1

        # NRR: use innings order (1st = batting first, 2nd = chasing)
        # ICC NRR rule: if a team is all out, the overs faced count as full 20
        # NRR = (runs_scored / overs_faced) - (runs_conceded / overs_bowled)
        # "overs_faced" for a team = actual overs if not all out, else 20
        # "overs_bowled" by a team = overs the opponent faced (with same all-out rule)
        innings = match.get("innings", [])
        if len(innings) >= 2:
            inn1_code = _resolve_inning_team(innings[0].get("team", ""), t1_full, t2_full)
            inn2_code = _resolve_inning_team(innings[1].get("team", ""), t1_full, t2_full)

            if inn1_code not in teams:
                inn1_code = t1
            if inn2_code not in teams:
                inn2_code = t2
            if inn1_code == inn2_code:
                inn2_code = t2 if inn1_code == t1 else t1

            r1 = innings[0].get("runs", 0)
            w1 = innings[0].get("wickets", 0)
            o1_raw = _overs_to_decimal(innings[0].get("overs", 0))
            # All out = 20 overs for NRR purposes
            o1 = 20.0 if w1 >= 10 else o1_raw

            r2 = innings[1].get("runs", 0)
            w2 = innings[1].get("wickets", 0)
            o2_raw = _overs_to_decimal(innings[1].get("overs", 0))
            o2 = 20.0 if w2 >= 10 else o2_raw

            if o1 > 0 and o2 > 0:
                # inn1_code scored r1 in o1 overs, faced bowling from inn2_code
                teams[inn1_code]["runs_for"] += r1
                teams[inn1_code]["overs_for"] += o1
                teams[inn2_code]["runs_against"] += r1
                teams[inn2_code]["overs_against"] += o1

                # inn2_code scored r2 in o2 overs, faced bowling from inn1_code
                teams[inn2_code]["runs_for"] += r2
                teams[inn2_code]["overs_for"] += o2
                teams[inn1_code]["runs_against"] += r2
                teams[inn1_code]["overs_against"] += o2

    rows = []
    for code, s in teams.items():
        nrr = 0.0
        if s["overs_for"] > 0 and s["overs_against"] > 0:
            nrr = (s["runs_for"] / s["overs_for"]) - (s["runs_against"] / s["overs_against"])
        rows.append({
            "Team": code, "M": s["M"], "W": s["W"], "L": s["L"],
            "NR": s["NR"], "Pts": s["Pts"], "NRR": round(nrr, 3),
        })

    df = pd.DataFrame(rows)
    df = df.sort_values(["Pts", "NRR"], ascending=[False, False]).reset_index(drop=True)
    df.index = df.index + 1
    df.index.name = "#"
    return df
