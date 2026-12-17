import json
import math
from pathlib import Path

import pytest

from api.factors import contributions
from ipl_core import predict as predict_mod
from ipl_core.predict import build_feature_row, predict_from_names
from ipl_core.venues import VENUE_TABLE

PARITY = Path(__file__).resolve().parents[2] / "tests" / "parity"
CASES = json.loads((PARITY / "cases.json").read_text(encoding="utf-8"))
EXPECTED = json.loads((PARITY / "expected.json").read_text(encoding="utf-8"))
KEY_BY_VENUE = {v.model_venue: k for k, v in VENUE_TABLE.items()}
VALID = [i for i, c in enumerate(CASES) if "Test Unknown Player" not in c["team1_xi"] + c["team2_xi"]]


def to_api_body(case):
    return {
        "team1": case["team1"], "team2": case["team2"], "venue_key": KEY_BY_VENUE[case["venue"]],
        "toss_winner": case["toss_winner"], "toss_decision": case["toss_decision"],
        "team1_xi": case["team1_xi"], "team2_xi": case["team2_xi"],
        "team1_impact": case["team1_impact"], "team2_impact": case["team2_impact"],
    }


BODY = to_api_body(CASES[0])


def logit(p):
    return math.log(p / (1 - p))


def msg(r):
    assert r.status_code == 422
    return r.json()["detail"][0]["message"]


def pick_xi(bundle, code, overseas, keeper=True):
    """11 distinct squad players with exactly `overseas` overseas ones (and a keeper, or none)."""
    t = bundle.squads[code]
    ov, roles = set(t["overseas"]), t["roles"]
    ok = [p for p in t["squad"] if keeper or roles[p] != "WK"]
    xi = [p for p in ok if p in ov][:overseas] + [p for p in ok if p not in ov]
    xi = xi[:11] if overseas == 0 else xi[:overseas] + [p for p in xi[overseas:] if p not in ov][: 11 - overseas]
    assert len(xi) == 11 and sum(p in ov for p in xi) == overseas
    return xi


def mi_body(bundle, xi, impact=None):
    return {**BODY, "team1": "MI", "team2": "CSK", "toss_winner": "MI", "team1_xi": xi,
            "team2_xi": pick_xi(bundle, "CSK", 2), "team1_impact": impact, "team2_impact": None}


def aliases_for(venue):
    info = VENUE_TABLE[KEY_BY_VENUE[venue]]
    return (info.model_venue, *info.history_names)


@pytest.mark.parametrize("i", VALID)
def test_predict_uses_venue_history(client, bundle, i):
    case = CASES[i]
    r = client.post("/predict", json=to_api_body(case))
    assert r.status_code == 200, r.text
    core = predict_from_names(
        bundle, case["team1"], case["team2"], case["venue"], case["toss_winner"], case["toss_decision"],
        case["team1_xi"], case["team2_xi"], case["team1_impact"], case["team2_impact"],
        venue_aliases=aliases_for(case["venue"]))
    assert r.json()["t1_prob"] == core["t1_prob"]
    if case["venue"] == "Narendra Modi Stadium":
        assert r.json()["t1_prob"] != EXPECTED["cases"][i]["result"]["t1_prob"]


def test_unknown_player_case_is_rejected(client):
    bad = next(c for c in CASES if "Test Unknown Player" in c["team1_xi"] + c["team2_xi"])
    assert "is not in the" in msg(client.post("/predict", json=to_api_body(bad)))


def test_fifth_overseas_in_xi_rejected(client, bundle):
    r = client.post("/predict", json=mi_body(bundle, pick_xi(bundle, "MI", 5)))
    assert msg(r) == "MI already has 4 overseas players. Swap one of them out first."


def test_overseas_impact_rejected_when_xi_has_four(client, bundle):
    t = bundle.squads["MI"]
    xi = pick_xi(bundle, "MI", 4)
    bench_ov = next(p for p in t["squad"] if p in t["overseas"] and p not in xi)
    r = client.post("/predict", json=mi_body(bundle, xi, bench_ov))
    assert msg(r) == "MI has 4 overseas players in the XI, so the impact player must be Indian."
    bench_in = next(p for p in t["squad"] if p not in t["overseas"] and p not in xi)
    assert client.post("/predict", json=mi_body(bundle, xi, bench_in)).status_code == 200


def test_duplicate_and_non_squad_players_rejected(client, bundle):
    xi = pick_xi(bundle, "MI", 2)
    dup = [*xi[:10], xi[0]]
    assert msg(client.post("/predict", json=mi_body(bundle, dup))) == f"{xi[0]} is picked twice."
    alien = [*xi[:10], "Virat Kohli"]
    assert msg(client.post("/predict", json=mi_body(bundle, alien))) == "Virat Kohli is not in the MI squad."


def test_short_xi_and_impact_from_xi_rejected(client, bundle):
    xi = pick_xi(bundle, "MI", 2)
    assert msg(client.post("/predict", json=mi_body(bundle, xi[:10]))) == "A playing XI needs exactly 11 players."
    assert msg(client.post("/predict", json=mi_body(bundle, xi, xi[0]))) == "The impact player must come from the bench."


def test_bad_enum_uses_the_same_error_shape(client):
    r = client.post("/predict", json={**BODY, "toss_decision": "sideways"})
    d = r.json()["detail"]
    assert r.status_code == 422 and d[0]["field"] == "toss_decision" and isinstance(d[0]["message"], str)
    r = client.post("/predict", json={**BODY, "venue_key": "nowhere"})
    assert r.status_code == 422 and r.json()["detail"][0]["field"] == "venue_key"


def test_player_without_stats_still_predicts(client, monkeypatch):   # Review Focus 1
    name = BODY["team1_xi"][3]
    real = predict_mod.resolve_player_name
    monkeypatch.setattr(predict_mod, "resolve_player_name",
                        lambda n, *a: (n, False) if n == name else real(n, *a))
    r = client.post("/predict", json=BODY)
    assert r.status_code == 200 and name in r.json()["unknown"]["team1"]
    assert f"No stats found for {name}; using average values." in r.json()["warnings"]


def test_contributions_sum_to_logit(client, bundle):
    out = client.post("/predict", json=BODY).json()
    res = predict_from_names(bundle, BODY["team1"], BODY["team2"], VENUE_TABLE[BODY["venue_key"]].model_venue,
                             BODY["toss_winner"], BODY["toss_decision"], BODY["team1_xi"], BODY["team2_xi"],
                             BODY["team1_impact"], BODY["team2_impact"], venue_aliases=aliases_for(CASES[0]["venue"]))
    row, _ = build_feature_row(
        BODY["team1"], BODY["team2"], VENUE_TABLE[BODY["venue_key"]].model_venue, BODY["toss_winner"],
        BODY["toss_decision"], res["resolved"]["team1"], res["resolved"]["team2"], bundle.elo_ratings,
        bundle.match_history, bundle.ipl_stats, bundle.lifetime_stats,
        res["resolved"]["team1_impact"], res["resolved"]["team2_impact"], aliases_for(CASES[0]["venue"]))
    per_feature, bias = contributions(bundle.model, bundle.feature_cols, row)
    assert len(per_feature) == 25
    assert [f["key"] for f in out["factors"]] == [
        "rating", "form", "head_to_head", "venue_record", "home", "toss", "xi_strength"]
    total = sum(f["contribution"] for f in out["factors"])
    assert abs(total + bias - logit(out["t1_prob"])) < 1e-4
    assert abs(total - sum(per_feature.values())) < 1e-6
    # class 1 is team1_wins (training.ipynb), so sum + bias == logit(t1_prob) means positive helps team1
    assert next(f for f in out["factors"] if f["key"] == "toss")["team1_value"] is None


def test_impact_reports_replaced_player_and_delta(client, bundle):
    for i in VALID:
        case = CASES[i]
        out = client.post("/predict", json=to_api_body(case)).json()
        for side, other in (("team1", "team2"), ("team2", "team1")):
            info = out["impact"][side]
            if not case[f"{side}_impact"]:
                assert info is None
                continue
            assert info["player"] == case[f"{side}_impact"]
            if not info["used"]:
                assert info["replaced"] is None and info["delta_prob"] == 0.0
                assert out["effective_xi"][side] == case[f"{side}_xi"]
                continue
            assert info["replaced"] in case[f"{side}_xi"]
            eff = out["effective_xi"][side]
            assert info["player"] in eff and info["replaced"] not in eff and len(eff) == 11
            without = predict_from_names(
                bundle, case["team1"], case["team2"], case["venue"], case["toss_winner"], case["toss_decision"],
                case["team1_xi"], case["team2_xi"],
                None if side == "team1" else case["team1_impact"],
                None if side == "team2" else case["team2_impact"],
                venue_aliases=aliases_for(case["venue"]))
            key = "t1_prob" if side == "team1" else "t2_prob"
            assert out[key] - info["delta_prob"] == pytest.approx(float(without[key]), abs=1e-9)
            return
    pytest.fail("no parity case exercised an impact substitution")


def test_missing_keeper_warning(client, bundle):
    xi = pick_xi(bundle, "MI", 2, keeper=False)
    r = client.post("/predict", json=mi_body(bundle, xi))
    assert r.status_code == 200
    assert "No wicketkeeper in MI's XI." in r.json()["warnings"]
    assert "No wicketkeeper in CSK's XI." not in r.json()["warnings"]


def test_recommend_impact_matches_parity(client):
    for r in EXPECTED["recommend"]:
        out = client.post("/recommend-impact", json={"team": r["team"], "xi": r["xi"], "bats_first": r["bats_first"]})
        assert out.status_code == 200 and out.json() == {"player": r["player"]}


def test_recommend_impact_validates_xi(client, bundle):
    r = client.post("/recommend-impact", json={"team": "MI", "xi": pick_xi(bundle, "MI", 2)[:5], "bats_first": True})
    assert msg(r) == "A playing XI needs exactly 11 players."
