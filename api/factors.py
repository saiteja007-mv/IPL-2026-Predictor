"""Group XGBoost's per-feature contributions into the seven factors the match screen explains."""
import numpy as np
import xgboost as xgb

# key, label, features, which predict_match fields feed team1_value / team2_value (None = not a single number)
FACTORS = [
    ("rating", "Team rating", ("team1_elo", "team2_elo", "elo_diff"), ("t1_elo", "t2_elo")),
    ("form", "Recent form", ("team1_form", "team2_form", "form_diff"), ("t1_form", "t2_form")),
    ("head_to_head", "Head to head", ("h2h_team1_wr",), ("h2h_t1_wins", "h2h_t2_wins")),
    ("venue_record", "Record at this ground", ("team1_venue_wr", "team2_venue_wr", "bat_first_pct"),
     ("t1_venue_wr", "t2_venue_wr")),
    ("home", "Home ground", ("team1_home", "team2_home"), ("t1_home", "t2_home")),
    ("toss", "Toss", ("toss_winner_is_team1", "toss_chose_bat"), None),
    ("xi_strength", "Playing XI strength", None, None),  # None = every feature not claimed above
]


def contributions(model, feature_cols, row) -> tuple[dict[str, float], float]:
    """Per-feature margin contributions toward team1 winning (class 1), plus the bias term.

    sum(values) + bias == logit(P(team1 wins)), so a positive value helps team1.
    """
    raw = model.get_booster().predict(xgb.DMatrix(row[feature_cols]), pred_contribs=True)[0]
    return {c: float(v) for c, v in zip(feature_cols, raw[:-1])}, float(raw[-1])


def _num(v):
    return None if v is None else float(np.asarray(v).item())


def factor_rows(per_feature: dict[str, float], result: dict) -> list[dict]:
    claimed = {f for _, _, feats, _ in FACTORS if feats for f in feats}
    rows = []
    for key, label, feats, fields in FACTORS:
        feats = feats or [c for c in per_feature if c not in claimed]
        rows.append({
            "key": key,
            "label": label,
            "team1_value": _num(result[fields[0]]) if fields else None,
            "team2_value": _num(result[fields[1]]) if fields else None,
            "contribution": sum(per_feature[f] for f in feats),
        })
    return rows
