"""Exact parity between ipl_core and the pinned output of the old Streamlit prediction path."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from ipl_core.artifacts import load_bundle
from ipl_core.points_table import build_points_table
from ipl_core.predict import predict_from_names, recommend_impact_player

HERE = Path(__file__).parent
FIX = Path(__file__).parents[1] / "fixtures" / "parity"
CASES = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
EXPECTED = json.loads((HERE / "expected.json").read_text(encoding="utf-8"))


def _plain(o):
    """numpy scalars -> plain Python, recursively, so impact profiles compare equal."""
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return _plain(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    return o


def test_predictions_match_streamlit_exactly():
    b = load_bundle(FIX)
    assert len(CASES) == len(EXPECTED["cases"]) == 14
    for case, exp in zip(CASES, EXPECTED["cases"]):
        out = predict_from_names(b, **case)
        assert set(exp["result"]) <= set(out)
        assert float(out["t1_prob"]) == exp["result"]["t1_prob"]
        assert {k: _plain(v) for k, v in out.items() if k in exp["result"]} == exp["result"]
        res = out["resolved"]
        assert res["team1"] == exp["resolved"]["team1_xi"]
        assert res["team2"] == exp["resolved"]["team2_xi"]
        assert res["team1_impact"] == exp["resolved"]["team1_impact"]
        assert res["team2_impact"] == exp["resolved"]["team2_impact"]
        unk = out["unknown"]
        assert sorted(unk["team1"] + unk["team2"]) == sorted(exp["unknown"])


def test_recommendations_match():
    b = load_bundle(FIX)
    assert EXPECTED["recommend"]
    for r in EXPECTED["recommend"]:
        team = b.squads[r["team"]]
        got = recommend_impact_player(
            r["xi"], team["squad"], set(team.get("overseas", [])), r["bats_first"],
            b.ipl_stats, b.lifetime_stats, b.full_to_cricsheet, b.all_cricsheet_names,
        )
        assert got == r["player"]


def test_points_table_matches():
    assert build_points_table(FIX).to_dict("records") == EXPECTED["points_table"]


def test_bundle_results_and_hash():
    b = load_bundle(FIX)
    assert b.results and b.latest_match_date >= max(d for d, _, _ in b.results)
    assert all(len(teams) <= 2 and isinstance(w, str) for _, teams, w in b.results)
    assert len(b.hash) == 32


def test_ipl_core_has_no_streamlit():
    code = ("import ipl_core.predict, ipl_core.artifacts, ipl_core.points_table, sys; "
            "assert 'streamlit' not in sys.modules and 'matplotlib' not in sys.modules")
    assert subprocess.run([sys.executable, "-c", code], cwd=HERE.parents[1]).returncode == 0
