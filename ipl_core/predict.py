"""Match prediction, impact-player recommendation and the name-in/prediction-out entry point."""
import pandas as pd

from .features import (
    build_effective_team_strength,
    get_h2h,
    get_team_form,
    get_venue_stats,
    is_home,
    team_bats_first,
)
from .names import resolve_player_name


def recommend_impact_player(
    team_xi,
    squad,
    overseas_set,
    bats_first,
    ipl_stats,
    lifetime_stats,
    full_to_cricsheet,
    all_cricsheet_names,
):
    """Pick the bench player with the biggest expected impact gain."""
    if len(team_xi) != 11 or not squad:
        return None

    overseas_in_xi = sum(1 for p in team_xi if p in overseas_set)
    resolved_xi = [
        resolve_player_name(player, full_to_cricsheet, all_cricsheet_names)[0]
        for player in team_xi
    ]

    best_player = None
    best_gain = 0.0

    for player in squad:
        if player in team_xi:
            continue
        if player in overseas_set and overseas_in_xi >= 4:
            continue

        resolved_player = resolve_player_name(player, full_to_cricsheet, all_cricsheet_names)[0]
        _, profile = build_effective_team_strength(
            resolved_xi,
            resolved_player,
            bats_first,
            ipl_stats,
            lifetime_stats,
        )

        phase_key = "bowling_phase" if bats_first else "batting_phase"
        gain = profile[phase_key]["score_gain"]
        if gain > best_gain:
            best_player = player
            best_gain = gain

    return best_player


def build_feature_row(
    team1_code, team2_code, venue, toss_winner_code, toss_decision,
    team1_xi, team2_xi, elo_ratings, match_history, ipl_stats, lifetime_stats,
    team1_impact_player=None, team2_impact_player=None, venue_aliases=None,
):
    """Assemble the 25-feature row. Returns (row, info); info is predict_match's result minus the probabilities."""
    # Elo
    t1_elo = elo_ratings.get(team1_code, 1500)
    t2_elo = elo_ratings.get(team2_code, 1500)

    # Form
    t1_form = get_team_form(team1_code, match_history)
    t2_form = get_team_form(team2_code, match_history)

    # H2H
    h2h_wr, t1_h2h_wins, t2_h2h_wins = get_h2h(team1_code, team2_code, match_history)

    # Venue
    t1_venue_wr, bat_first_pct = get_venue_stats(team1_code, venue, match_history, venue_aliases)
    t2_venue_wr, _ = get_venue_stats(team2_code, venue, match_history, venue_aliases)

    # Toss
    toss_is_t1 = 1 if toss_winner_code == team1_code else 0
    chose_bat = 1 if toss_decision == "bat" else 0

    # Home
    t1_home = is_home(team1_code, venue)
    t2_home = is_home(team2_code, venue)

    # Player strength, adjusted for the projected impact substitute.
    t1_bats_first = team_bats_first(team1_code, toss_winner_code, toss_decision)
    t2_bats_first = team_bats_first(team2_code, toss_winner_code, toss_decision)

    t1_strength, t1_impact_profile = build_effective_team_strength(
        team1_xi,
        team1_impact_player,
        t1_bats_first,
        ipl_stats,
        lifetime_stats,
    )
    t2_strength, t2_impact_profile = build_effective_team_strength(
        team2_xi,
        team2_impact_player,
        t2_bats_first,
        ipl_stats,
        lifetime_stats,
    )

    t1_bat_sr = t1_strength["batting_sr"]
    t1_bowl_econ = t1_strength["bowling_econ"]
    t1_exp = t1_strength["experience"]
    t1_avg_runs = t1_strength["avg_runs"]

    t2_bat_sr = t2_strength["batting_sr"]
    t2_bowl_econ = t2_strength["bowling_econ"]
    t2_exp = t2_strength["experience"]
    t2_avg_runs = t2_strength["avg_runs"]

    features = pd.DataFrame([{
        "team1_elo": t1_elo,
        "team2_elo": t2_elo,
        "elo_diff": t1_elo - t2_elo,
        "team1_form": t1_form,
        "team2_form": t2_form,
        "form_diff": t1_form - t2_form,
        "h2h_team1_wr": h2h_wr,
        "team1_venue_wr": t1_venue_wr,
        "team2_venue_wr": t2_venue_wr,
        "bat_first_pct": bat_first_pct,
        "toss_winner_is_team1": toss_is_t1,
        "toss_chose_bat": chose_bat,
        "team1_home": t1_home,
        "team2_home": t2_home,
        "team1_bat_sr": t1_bat_sr,
        "team1_bowl_econ": t1_bowl_econ,
        "team1_experience": t1_exp,
        "team1_avg_runs": t1_avg_runs,
        "team2_bat_sr": t2_bat_sr,
        "team2_bowl_econ": t2_bowl_econ,
        "team2_experience": t2_exp,
        "team2_avg_runs": t2_avg_runs,
        "bat_sr_diff": t1_bat_sr - t2_bat_sr,
        "bowl_econ_diff": t1_bowl_econ - t2_bowl_econ,
        "experience_diff": t1_exp - t2_exp,
    }])

    info = {
        "t1_elo": t1_elo,
        "t2_elo": t2_elo,
        "t1_form": t1_form,
        "t2_form": t2_form,
        "h2h_t1_wins": t1_h2h_wins,
        "h2h_t2_wins": t2_h2h_wins,
        "t1_venue_wr": t1_venue_wr,
        "t2_venue_wr": t2_venue_wr,
        "bat_first_pct": bat_first_pct,
        "t1_home": t1_home,
        "t2_home": t2_home,
        "t1_bat_sr": t1_bat_sr,
        "t2_bat_sr": t2_bat_sr,
        "t1_bowl_econ": t1_bowl_econ,
        "t2_bowl_econ": t2_bowl_econ,
        "t1_exp": t1_exp,
        "t2_exp": t2_exp,
        "team1_impact": t1_impact_profile,
        "team2_impact": t2_impact_profile,
    }
    return features, info


def predict_match(
    team1_code, team2_code, venue, toss_winner_code, toss_decision,
    team1_xi, team2_xi, model, feature_cols, elo_ratings, match_history,
    ipl_stats, lifetime_stats,
    team1_impact_player=None, team2_impact_player=None, venue_aliases=None,
):
    """Run prediction and return results dict."""
    features, info = build_feature_row(
        team1_code, team2_code, venue, toss_winner_code, toss_decision,
        team1_xi, team2_xi, elo_ratings, match_history, ipl_stats, lifetime_stats,
        team1_impact_player, team2_impact_player, venue_aliases,
    )
    prob = model.predict_proba(features[feature_cols])[0]
    return {"t1_prob": prob[1], "t2_prob": prob[0], **info}


def predict_from_names(b, team1, team2, venue, toss_winner, toss_decision,
                       team1_xi, team2_xi, team1_impact=None, team2_impact=None, venue_aliases=None):
    """Port of the Streamlit UI path: resolve every name, collect unknowns, then predict_match.

    team1/team2/toss_winner are team codes. Returns the predict_match dict plus
    resolved {team1, team2, team1_impact, team2_impact} and unknown {team1, team2}.
    """
    resolved_t1 = []
    resolved_t2 = []
    unknown_t1 = []
    unknown_t2 = []

    for name in team1_xi:
        resolved, found = resolve_player_name(name, b.full_to_cricsheet, b.all_cricsheet_names)
        resolved_t1.append(resolved)
        if not found:
            unknown_t1.append(name)

    for name in team2_xi:
        resolved, found = resolve_player_name(name, b.full_to_cricsheet, b.all_cricsheet_names)
        resolved_t2.append(resolved)
        if not found:
            unknown_t2.append(name)

    resolved_t1_impact = None
    if team1_impact:
        resolved_t1_impact, found = resolve_player_name(team1_impact, b.full_to_cricsheet, b.all_cricsheet_names)
        if not found:
            unknown_t1.append(team1_impact)

    resolved_t2_impact = None
    if team2_impact:
        resolved_t2_impact, found = resolve_player_name(team2_impact, b.full_to_cricsheet, b.all_cricsheet_names)
        if not found:
            unknown_t2.append(team2_impact)

    result = predict_match(
        team1, team2, venue, toss_winner, toss_decision,
        resolved_t1, resolved_t2, b.model, b.feature_cols, b.elo_ratings, b.match_history,
        b.ipl_stats, b.lifetime_stats,
        team1_impact_player=resolved_t1_impact,
        team2_impact_player=resolved_t2_impact,
        venue_aliases=venue_aliases,
    )
    result["resolved"] = {
        "team1": resolved_t1,
        "team2": resolved_t2,
        "team1_impact": resolved_t1_impact,
        "team2_impact": resolved_t2_impact,
    }
    result["unknown"] = {"team1": unknown_t1, "team2": unknown_t2}
    return result
