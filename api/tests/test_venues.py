from ipl_core.constants import HOME_GROUNDS, VENUES
from ipl_core.features import is_home
from ipl_core.venues import VENUE_TABLE


def test_venue_table_has_14_keys_and_parity_strings():
    assert len(VENUE_TABLE) == 14
    assert {v.model_venue for k, v in VENUE_TABLE.items() if k != "vizag"} == set(VENUES)


def test_history_names_exist_in_match_history(bundle):
    seen = {m["venue"] for m in bundle.match_history}
    assert all(n in seen for v in VENUE_TABLE.values() for n in v.history_names)


def test_home_teams_are_home_at_their_ground():
    for code, ground in HOME_GROUNDS.items():
        key = next(k for k, v in VENUE_TABLE.items() if v.model_venue == ground)
        assert is_home(code, VENUE_TABLE[key].model_venue) == 1


def test_home_team_follows_the_model_not_the_spec_column():
    assert VENUE_TABLE["raipur"].home_team == "RCB"
    assert VENUE_TABLE["vizag"].home_team is None


def test_venues_endpoint(client):
    rows = client.get("/venues").json()
    assert len(rows) == 14
    assert rows[0]["data_url"] == f"/venues/{rows[0]['key']}.json"
