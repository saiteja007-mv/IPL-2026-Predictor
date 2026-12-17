from ipl_core.venues import VENUE_TABLE
from test_predict import BODY, pick_xi


def test_motera_venue_record_counts_every_spelling(client, bundle):
    names = set(VENUE_TABLE["motera"].history_names)
    games = [m for m in bundle.match_history
             if m["venue"] in names and "GT" in (m["team1"], m["team2"])]
    assert games, "fixture has no GT games at motera"
    expected = sum(1 for m in games if m["winner"] == "GT") / len(games)
    assert expected != 0.5

    body = {**BODY, "team1": "GT", "team2": "MI", "venue_key": "motera", "toss_winner": "GT",
            "team1_xi": pick_xi(bundle, "GT", 2), "team2_xi": pick_xi(bundle, "MI", 2),
            "team1_impact": None, "team2_impact": None}
    out = client.post("/predict", json=body)
    assert out.status_code == 200, out.text
    row = next(f for f in out.json()["factors"] if f["key"] == "venue_record")
    assert row["team1_value"] != 0.5
    assert row["team1_value"] == expected
