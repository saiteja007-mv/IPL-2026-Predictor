"""Freeze the CURRENT Streamlit prediction path as parity evidence.

Execs streamlit_app.py up to its auth gate (definitions only, no UI, no network) against the pinned copies
in tests/fixtures/parity/, replays the UI path (streamlit_app.py ~2040-2109) for a fixed set of cases, and
writes tests/parity/cases.json (only if missing) and tests/parity/expected.json.

Run: python tests/parity/capture.py
"""
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "parity"
CASES_PATH = HERE / "cases.json"
EXPECTED_PATH = HERE / "expected.json"

logging.disable(logging.WARNING)  # streamlit "no runtime" warnings

src = (ROOT / "streamlit_app.py").read_text(encoding="utf-8")
os.chdir(FIXTURES)  # the old loaders use cwd-relative "Models/..." and "Datasets/..." paths
ns = {"__name__": "check"}
exec(compile(src[: src.index("# Auth Gate")], "streamlit_app.py", "exec"), ns)  # definitions only

model, feature_cols, elo_ratings, alias_map, match_history = ns["load_model"]()
ipl_stats, lifetime_stats = ns["load_player_stats"]()
full_to_cricsheet, _players_meta = ns["build_name_resolver"]()
all_cricsheet_names = sorted(set(list(ipl_stats.keys()) + list(lifetime_stats.keys())))  # as streamlit_app.py:1647
resolve = ns["resolve_player_name"]
VENUES = ns["VENUES"]

SQUADS = json.loads((FIXTURES / "Datasets" / "ipl_2027_squads.json").read_text(encoding="utf-8"))["teams"]
CODES = list(SQUADS)  # file order, fixed
UNKNOWN = "Test Unknown Player"


def plain(o):
    """Recursively convert numpy / pandas scalars to plain Python so json round-trips exactly."""
    if isinstance(o, dict):
        return {str(k): plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return plain(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    return o


def build_xi(code):
    """Walk the squad order, take players until 11, skipping any overseas player past the fourth."""
    t = SQUADS[code]
    overseas, xi, n_over = set(t["overseas"]), [], 0
    for p in t["squad"]:
        if len(xi) == 11:
            break
        if p in overseas:
            if n_over >= 4:
                continue
            n_over += 1
        xi.append(p)
    return xi


def pick_impact(code, xi):
    """First bench player in squad order, respecting the overseas cap of 4 in the XI."""
    t = SQUADS[code]
    overseas = set(t["overseas"])
    n_over = sum(1 for p in xi if p in overseas)
    for p in t["squad"]:
        if p in xi or p == UNKNOWN:
            continue
        if p in overseas and n_over >= 4:
            continue
        return p
    return None


def make_cases():
    cases = []
    for i in range(14):
        # i 0-12: one per VENUES string; i 13: unknown-player case, venue repeats VENUES[0] by rule
        venue = VENUES[i] if i < len(VENUES) else VENUES[0]
        t1, t2 = CODES[i % 10], CODES[(i + 3) % 10]
        xi1, xi2 = build_xi(t1), build_xi(t2)
        if i == 13:
            xi1 = xi1[:10] + [UNKNOWN]  # made-up name replaces the eleventh squad player
        want1, want2 = i % 4 in (0, 1), i % 4 in (0, 2)  # impact: both, team1 only, team2 only, neither
        cases.append({
            "team1": t1, "team2": t2, "venue": venue,
            "toss_winner": t1 if i % 2 == 0 else t2,
            "toss_decision": "bat" if i % 3 != 1 else "field",
            "team1_xi": xi1, "team2_xi": xi2,
            "team1_impact": pick_impact(t1, xi1) if want1 else None,
            "team2_impact": pick_impact(t2, xi2) if want2 else None,
        })
    return cases


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def run_case(c):
    """Replay the UI path: resolve every XI name and impact, then predict_match."""
    resolved1, resolved2, unknown = [], [], []
    for xi, out in ((c["team1_xi"], resolved1), (c["team2_xi"], resolved2)):
        for name in xi:
            resolved, found = resolve(name, full_to_cricsheet, all_cricsheet_names)
            out.append(resolved)
            if not found:
                unknown.append(name)
    imp = {}
    for key in ("team1_impact", "team2_impact"):
        imp[key] = None
        if c[key]:
            imp[key], found = resolve(c[key], full_to_cricsheet, all_cricsheet_names)
            if not found:
                unknown.append(c[key])
    result = ns["predict_match"](
        c["team1"], c["team2"], c["venue"], c["toss_winner"], c["toss_decision"],
        resolved1, resolved2, model, feature_cols, elo_ratings, match_history,
        ipl_stats, lifetime_stats,
        team1_impact_player=imp["team1_impact"], team2_impact_player=imp["team2_impact"],
    )
    return {
        "result": plain(result),
        "resolved": {"team1_xi": resolved1, "team2_xi": resolved2, **imp},
        "unknown": unknown,
    }


def main():
    if not CASES_PATH.exists():
        write_json(CASES_PATH, make_cases())
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    assert len(cases) == 14 and cases[-1]["team1_xi"].count(UNKNOWN) == 1  # R2: unknown case is last
    assert sorted(c["venue"] for c in cases[:13]) == sorted(VENUES)  # every VENUES string once

    expected_cases = [run_case(c) for c in cases]

    recommend = []
    for c in cases[:4]:
        for side in ("team1", "team2"):
            code, xi = c[side], c[f"{side}_xi"]
            bats_first = ns["team_bats_first"](code, c["toss_winner"], c["toss_decision"])
            player = ns["recommend_impact_player"](
                xi, SQUADS[code]["squad"], set(SQUADS[code]["overseas"]), bats_first,
                ipl_stats, lifetime_stats, full_to_cricsheet, all_cricsheet_names,
            )
            recommend.append({"team": code, "xi": xi, "bats_first": bats_first, "player": player})

    table = plain(ns["build_points_table"]().to_dict("records"))

    write_json(EXPECTED_PATH, {"cases": expected_cases, "recommend": recommend, "points_table": table})
    print(f"{len(cases)} cases, {len(recommend)} recommendations, {len(table)} points-table rows written")


if __name__ == "__main__":
    main()
