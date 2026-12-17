from api.cards import card_ratings, default_xi


def test_squads_shape(client):
    teams = client.get("/squads").json()["teams"]
    players = [p for t in teams.values() for p in t["players"]]
    assert len(teams) == 10 and len(players) == 249
    assert {p["role"] for p in players} <= {"BAT", "WK", "AR", "PACE", "SPIN"}
    assert all(p["rating"] is None or 0 <= p["rating"] <= 99 for p in players)


def test_default_xi_is_valid(client):
    for t in client.get("/squads").json()["teams"].values():
        xi = t["default_xi"]
        by = {p["name"]: p for p in t["players"]}
        assert len(set(xi)) == 11 and sum(by[n]["overseas"] for n in xi) <= 4
        assert any(by[n]["role"] == "WK" for n in xi)


def test_unrated_players_have_no_rating_or_stats(client):
    players = [p for t in client.get("/squads").json()["teams"].values() for p in t["players"]]
    for p in players:
        if p["stats_source"] == "none":
            assert p["rating"] is None and p["batting_rating"] is None and p["bowling_rating"] is None
            assert set(p["stats"].values()) == {None}
        else:
            assert p["batting_rating"] is not None and p["bowling_rating"] is not None


def test_ratings_cached_per_hash(bundle):
    assert card_ratings(bundle) is card_ratings(bundle)


def test_default_xi_swaps_in_a_keeper():
    team = {"squad": [f"b{i}" for i in range(11)] + ["k"], "overseas": [],
            "roles": {**{f"b{i}": "BAT" for i in range(11)}, "k": "WK"}}
    xi = default_xi(team)
    assert len(xi) == 11 and "k" in xi and "b10" not in xi
