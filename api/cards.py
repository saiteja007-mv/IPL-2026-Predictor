"""Card ratings (percentile ranks), stats provenance and default XI. Cached per Bundle.hash."""
import math
from dataclasses import dataclass
from typing import Literal

from ipl_core.artifacts import Bundle
from ipl_core.features import batting_score, bowling_score
from ipl_core.names import get_player_stats, resolve_player_name

SEASON = 2027
MIN_BALLS_BOWLED = 120  # 20 overs
MIN_BATTING_INNINGS = 5
Source = Literal["ipl", "state_league", "t20_career", "none"]


@dataclass(frozen=True)
class CardRating:
    batting: int | None
    bowling: int | None
    overall: int | None


def stats_source(b: Bundle, resolved: str) -> Source:
    # Order matches check_squads_2027.py
    if resolved in b.ipl_stats:
        return "ipl"
    if resolved in b.supplemental_names:
        return "state_league"
    if resolved in b.lifetime_stats:
        return "t20_career"
    return "none"


def _resolved(b: Bundle, name: str) -> str:
    return resolve_player_name(name, b.full_to_cricsheet, b.all_cricsheet_names)[0]


def _percentiles(values: list[float]) -> list[int]:
    """round(99 * rank / (n - 1)); rank is 0-based, ties get the average rank."""
    n = len(values)
    if n < 2:
        return [0] * n
    order = sorted(range(n), key=values.__getitem__)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2
        i = j + 1
    return [round(99 * r / (n - 1)) for r in ranks]


_ratings_cache: dict[str, dict[str, CardRating]] = {}
_payload_cache: dict[str, dict] = {}


def _count(s: dict, key: str) -> float:
    v = s.get(key)
    return 0.0 if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def _rank_eligible(scores: list[float | None]) -> list[int | None]:
    """Percentile only among non-None scores; None stays None."""
    idx = [i for i, v in enumerate(scores) if v is not None]
    pct = _percentiles([scores[i] for i in idx])
    out: list[int | None] = [None] * len(scores)
    for i, p in zip(idx, pct):
        out[i] = p
    return out


def card_ratings(b: Bundle) -> dict[str, CardRating]:
    """Rating per squad full name. Each skill is ranked only among players with a real sample in it (R21)."""
    if b.hash in _ratings_cache:
        return _ratings_cache[b.hash]
    out: dict[str, CardRating] = {}
    rows = []  # (name, role) for players with real stats
    bat_scores: list[float | None] = []
    bowl_scores: list[float | None] = []
    for t in b.squads.values():
        for name in t["squad"]:
            res = _resolved(b, name)
            if stats_source(b, res) == "none":
                out[name] = CardRating(None, None, None)
                continue
            s = get_player_stats(res, b.ipl_stats, b.lifetime_stats)
            rows.append((name, t["roles"][name]))
            bat_scores.append(batting_score(s) if _count(s, "batting_innings") >= MIN_BATTING_INNINGS else None)
            bowl_scores.append(bowling_score(s) if _count(s, "balls_bowled") >= MIN_BALLS_BOWLED else None)
    bat, bowl = _rank_eligible(bat_scores), _rank_eligible(bowl_scores)
    for (name, role), bt, bw in zip(rows, bat, bowl):
        if role in ("BAT", "WK"):
            overall = bt
        elif role in ("PACE", "SPIN"):
            overall = bw
        else:
            have = [v for v in (bt, bw) if v is not None]
            overall = max(have) if have else None
        out[name] = CardRating(bt, bw, overall)
    _ratings_cache.clear()  # keep only the latest hash
    _ratings_cache[b.hash] = out
    return out


def default_xi(team: dict) -> list[str]:
    squad, overseas, roles = team["squad"], set(team["overseas"]), team["roles"]
    xi, n_over = [], 0
    for p in squad:
        if len(xi) == 11:
            break
        if p in overseas:
            if n_over == 4:
                continue
            n_over += 1
        xi.append(p)
    if not any(roles[p] == "WK" for p in xi):
        wk = next((p for p in squad if p not in xi and roles[p] == "WK" and (p not in overseas or n_over < 4)), None)
        out = next((p for p in reversed(xi) if p not in overseas and roles[p] == "BAT"), None)
        if wk and out:
            xi[xi.index(out)] = wk
    return xi


def _num(v, cast):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return cast(v)


def _stats_block(s: dict) -> dict:
    # matches <- "experience"; the rest map 1:1. Missing keys stay None.
    return {
        "matches": _num(s.get("experience"), int),
        "batting_sr": _num(s.get("batting_sr"), float),
        "avg_runs": _num(s.get("avg_runs"), float),
        "bowling_econ": _num(s.get("bowling_econ"), float),
        "wickets": _num(s.get("wickets"), int),
    }


def squads_payload(b: Bundle) -> dict:
    if b.hash in _payload_cache:
        return _payload_cache[b.hash]
    ratings = card_ratings(b)
    teams = {}
    for code, t in b.squads.items():
        overseas = set(t["overseas"])
        players = []
        for name in t["squad"]:
            res = _resolved(b, name)
            src = stats_source(b, res)
            r = ratings[name]
            stats = (_stats_block(get_player_stats(res, b.ipl_stats, b.lifetime_stats)) if src != "none"
                     else dict.fromkeys(("matches", "batting_sr", "avg_runs", "bowling_econ", "wickets")))
            players.append({
                "name": name, "role": t["roles"][name], "overseas": name in overseas,
                "rating": r.overall, "batting_rating": r.batting, "bowling_rating": r.bowling,
                "stats_source": src, "stats": stats,
            })
        teams[code] = {"name": t["full_name"], "captain": t["captain"], "home_ground": t["home_ground"],
                       "players": players, "default_xi": default_xi(t)}
    payload = {"season": SEASON, "teams": teams}
    _payload_cache.clear()
    _payload_cache[b.hash] = payload
    return payload
