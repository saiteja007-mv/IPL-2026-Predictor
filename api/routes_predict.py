from fastapi import APIRouter, Depends

from ipl_core.artifacts import Bundle
from ipl_core.predict import build_feature_row, predict_from_names, recommend_impact_player
from ipl_core.venues import VENUE_TABLE

from .deps import get_bundle
from .factors import contributions, factor_rows
from .ratelimit import rate_limit
from .schemas import PredictIn, PredictOut, RecommendIn, RecommendOut
from .validation import err, check_impact, check_team, check_xi, raise_if

router = APIRouter(dependencies=[Depends(rate_limit)])


def _validate(b: Bundle, body: PredictIn) -> None:
    errors = []
    if body.venue_key not in VENUE_TABLE:
        errors.append(err("venue_key", f"Unknown venue {body.venue_key}."))
    for f in ("team1", "team2"):
        errors += check_team(b, getattr(body, f), f)
    if not errors and body.team1 == body.team2:
        errors.append(err("team2", "A team can't play itself."))
    if body.toss_winner not in (body.team1, body.team2):
        errors.append(err("toss_winner", "The toss winner must be one of the two teams."))
    if not errors:
        for f in ("team1", "team2"):
            team, xi, imp = getattr(body, f), getattr(body, f + "_xi"), getattr(body, f + "_impact")
            errors += check_xi(b, team, xi, f + "_xi") + check_impact(b, team, xi, imp, f + "_impact")
    raise_if(errors)


def _effective_xi(profile: dict, xi: list[str], resolved_xi: list[str], impact: str) -> tuple[str | None, list[str]]:
    """Squad name that makes way for the impact player, and the XI after the swap."""
    if not profile["used"]:
        return None, list(xi)
    gone = profile[profile["strategy"] + "_phase"]["replaced_player"]
    # ponytail: first match; two squad names resolving to one stats name could swap the wrong twin.
    i = resolved_xi.index(gone)
    return xi[i], [impact if j == i else p for j, p in enumerate(xi)]


@router.post("/predict", response_model=PredictOut)
def predict(body: PredictIn, b: Bundle = Depends(get_bundle)):
    _validate(b, body)
    info = VENUE_TABLE[body.venue_key]
    venue = info.model_venue
    aliases = (info.model_venue, *info.history_names)
    args = (b, body.team1, body.team2, venue, body.toss_winner, body.toss_decision, body.team1_xi, body.team2_xi)
    res = predict_from_names(*args, body.team1_impact, body.team2_impact, venue_aliases=aliases)
    res_names = res["resolved"]

    row, _ = build_feature_row(
        body.team1, body.team2, venue, body.toss_winner, body.toss_decision,
        res_names["team1"], res_names["team2"], b.elo_ratings, b.match_history, b.ipl_stats, b.lifetime_stats,
        res_names["team1_impact"], res_names["team2_impact"], aliases,
    )
    per_feature, _bias = contributions(b.model, b.feature_cols, row)

    impact, effective = {}, {}
    for side, prob_key in (("team1", "t1_prob"), ("team2", "t2_prob")):
        xi, imp = getattr(body, side + "_xi"), getattr(body, side + "_impact")
        effective[side], info = list(xi), None
        if imp:
            replaced, effective[side] = _effective_xi(res[side + "_impact"], xi, res_names[side], imp)
            used = replaced is not None
            delta = 0.0
            if used:  # same request with only this team's impact player removed
                other = {"team1_impact": body.team1_impact, "team2_impact": body.team2_impact}
                other[side + "_impact"] = None
                without = predict_from_names(*args, other["team1_impact"], other["team2_impact"], venue_aliases=aliases)
                delta = float(res[prob_key]) - float(without[prob_key])
            info = {"player": imp, "replaced": replaced, "used": used, "delta_prob": delta}
        impact[side] = info

    warnings = []
    for side in ("team1", "team2"):
        team = getattr(body, side)
        if not any(b.squads[team]["roles"].get(p) == "WK" for p in getattr(body, side + "_xi")):
            warnings.append(f"No wicketkeeper in {team}'s XI.")
    for side in ("team1", "team2"):
        warnings += [f"No stats found for {p}; using average values." for p in res["unknown"][side]]

    return {
        "t1_prob": float(res["t1_prob"]),
        "t2_prob": float(res["t2_prob"]),
        "factors": factor_rows(per_feature, res),
        "impact": impact,
        "effective_xi": effective,
        "unknown": res["unknown"],
        "warnings": warnings,
    }


@router.post("/recommend-impact", response_model=RecommendOut)
def recommend_impact(body: RecommendIn, b: Bundle = Depends(get_bundle)):
    raise_if(check_team(b, body.team, "team") or check_xi(b, body.team, body.xi, "xi"))
    team = b.squads[body.team]
    player = recommend_impact_player(
        body.xi, team["squad"], set(team.get("overseas", [])), body.bats_first,
        b.ipl_stats, b.lifetime_stats, b.full_to_cricsheet, b.all_cricsheet_names,
    )
    return {"player": player}
