from dataclasses import replace

from api.cards import CardRating, card_ratings, stats_source, MIN_BALLS_BOWLED, MIN_BATTING_INNINGS
from ipl_core.names import get_player_stats, resolve_player_name


def _squad(names, roles):
    return {"squad": names, "overseas": [], "roles": dict(zip(names, roles)), "full_name": "T", "captain": None,
            "home_ground": ""}


def test_none_player_gets_no_rating_and_does_not_shift_others(bundle):
    real = ["Virat Kohli", "Rohit Sharma", "Jasprit Bumrah", "Rashid Khan"]
    roles = ["BAT", "BAT", "PACE", "SPIN"]
    ghost = "Zzqx Wvbnm Plkjh"
    res, _ = resolve_player_name(ghost, bundle.full_to_cricsheet, bundle.all_cricsheet_names)
    assert stats_source(bundle, res) == "none"
    base = replace(bundle, hash="t-base", squads={"A": _squad(real, roles)})
    with_ghost = replace(bundle, hash="t-ghost", squads={"A": _squad(real + [ghost], roles + ["AR"])})
    r0, r1 = card_ratings(base), card_ratings(with_ghost)
    assert r1[ghost] == CardRating(None, None, None)
    assert all(r1[n] == r0[n] for n in real)


def test_fixture_eligibility_matches_thresholds(bundle):
    # Real data: bowling/batting rating is None exactly when the sample is below the threshold.
    r = card_ratings(bundle)
    checked_none = 0
    for t in bundle.squads.values():
        for name in t["squad"]:
            res, _ = resolve_player_name(name, bundle.full_to_cricsheet, bundle.all_cricsheet_names)
            if stats_source(bundle, res) == "none":
                continue
            s = get_player_stats(res, bundle.ipl_stats, bundle.lifetime_stats)
            assert (r[name].bowling is None) == (float(s.get("balls_bowled") or 0) < MIN_BALLS_BOWLED)
            assert (r[name].batting is None) == (float(s.get("batting_innings") or 0) < MIN_BATTING_INNINGS)
            checked_none += r[name].bowling is None
    assert checked_none > 0  # the None branch really runs on the fixture


def test_small_samples_are_not_ranked(bundle):
    names = ["Bat Enough", "Bat Few", "Bowl Enough", "Bowl Few", "Bowl Enough2"]
    stats = {
        "Bat Enough": dict(batting_sr=140, avg_runs=30, batting_innings=MIN_BATTING_INNINGS, balls_bowled=0, bowling_innings=0, bowling_econ=0),
        "Bat Few": dict(batting_sr=200, avg_runs=80, batting_innings=MIN_BATTING_INNINGS - 1, balls_bowled=0, bowling_innings=0, bowling_econ=0),
        "Bowl Enough": dict(batting_sr=100, avg_runs=5, batting_innings=MIN_BATTING_INNINGS, balls_bowled=MIN_BALLS_BOWLED, bowling_innings=10, bowling_econ=8),
        "Bowl Few": dict(batting_sr=100, avg_runs=5, batting_innings=MIN_BATTING_INNINGS, balls_bowled=MIN_BALLS_BOWLED - 1, bowling_innings=1, bowling_econ=5),
        "Bowl Enough2": dict(batting_sr=100, avg_runs=5, batting_innings=MIN_BATTING_INNINGS, balls_bowled=240, bowling_innings=20, bowling_econ=9),
    }
    b = replace(bundle, hash="t-small", ipl_stats=stats, lifetime_stats={}, full_to_cricsheet={},
                all_cricsheet_names=names,
                squads={"A": _squad(names, ["BAT", "BAT", "PACE", "PACE", "PACE"])})
    r = card_ratings(b)
    assert r["Bat Few"].batting is None and r["Bat Few"].bowling is None and r["Bat Few"].overall is None
    assert r["Bowl Few"].bowling is None and r["Bowl Few"].overall is None
    assert r["Bat Enough"].batting is not None and r["Bat Enough"].bowling is None
    assert r["Bowl Enough"].bowling == 99 and r["Bowl Enough2"].bowling == 0  # econ 8 beats 9
    assert 0 <= r["Bowl Enough"].overall <= 99
