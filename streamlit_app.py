"""
IPL 2027 Match Predictor — Streamlit Web App

Run: streamlit run app.py
Requires: trained model artifacts in Models/ (run training.ipynb first)
"""

import os
import re
import json
import logging
import datetime
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from collections import defaultdict
from pathlib import Path

try:
    from supabase import create_client, Client
except ImportError:
    create_client = None
    Client = None

try:
    import requests as _requests
except ImportError:
    _requests = None

# ============================================================
# Page Config
# ============================================================
st.set_page_config(
    page_title="IPL 2027 Predictor",
    page_icon="🏏",
    layout="wide",
)

# ============================================================
# Custom CSS
# ============================================================
st.markdown("""
<style>
    /* Dark cricket theme */
    .main-title {
        text-align: center;
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(90deg, #ff6b35, #f7c948);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .sub-title {
        text-align: center;
        color: #888;
        font-size: 1rem;
        margin-top: 0;
    }
    .winner-box {
        text-align: center;
        padding: 30px;
        border-radius: 16px;
        background: linear-gradient(135deg, #1a472a, #2d6a4f);
        border: 2px solid #52b788;
        margin: 20px 0;
    }
    .winner-name {
        font-size: 2rem;
        font-weight: 800;
        color: #d4af37;
    }
    .winner-label {
        font-size: 0.9rem;
        color: #95d5b2;
        text-transform: uppercase;
        letter-spacing: 3px;
    }
    .stat-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
    }
    .stat-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #58a6ff;
    }
    .stat-label {
        font-size: 0.8rem;
        color: #8b949e;
        text-transform: uppercase;
    }
    .prob-bar {
        height: 40px;
        border-radius: 8px;
        display: flex;
        overflow: hidden;
        margin: 10px 0;
    }
    .prob-t1 {
        background: linear-gradient(90deg, #2196F3, #42A5F5);
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-weight: 700;
        font-size: 0.9rem;
    }
    .prob-t2 {
        background: linear-gradient(90deg, #FF5722, #FF7043);
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-weight: 700;
        font-size: 0.9rem;
    }
    .insight-card {
        background: #0d1117;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 12px 16px;
        margin: 6px 0;
    }
    .insight-title {
        color: #8b949e;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .insight-value {
        font-size: 1.3rem;
        font-weight: 600;
        color: #e6edf3;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# Team Data
# ============================================================
from ipl_core import artifacts as _core_artifacts  # noqa: E402  (shared with the FastAPI back end)
from ipl_core import names as _core_names  # noqa: E402
from ipl_core import points_table as _core_points_table  # noqa: E402
from ipl_core.constants import ELO_K_FACTOR, TEAMS, TEAM_SHORT, VENUES  # noqa: E402
from ipl_core.features import apply_impact_substitution, team_bats_first  # noqa: E402
from ipl_core.names import infer_player_role, resolve_player_name  # noqa: E402
from ipl_core.points_table import _resolve_inning_team  # noqa: E402
from ipl_core.predict import predict_match, recommend_impact_player  # noqa: E402

# Overseas (non-Indian) players per team — max 4 allowed in playing XI.
# Filled from Datasets/ipl_2027_squads.json where the squads load.
OVERSEAS_PLAYERS = {}

LOGO_DIR = "IPL Team logos/processed"

# ============================================================
# Live Data Update — fetch new IPL 2026 results from CricAPI
# ============================================================
CRICAPI_BASE = "https://api.cricapi.com/v1"
CRICAPI_KEY = os.environ.get("CRICAPI_KEY", "")
IPL_2026_SERIES_ID = "87c62aac-bc3c-4738-ab93-19da0690488f"
UPDATE_LOG_PATH = Path("Datasets/update_log.json")

_update_log = logging.getLogger("live_update")


def _cricapi_get(endpoint: str, params: dict | None = None) -> dict | None:
    """Safe CricAPI call; returns None on failure."""
    if _requests is None:
        return None
    params = params or {}
    params["apikey"] = CRICAPI_KEY
    try:
        resp = _requests.get(f"{CRICAPI_BASE}/{endpoint}", params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        return data if data.get("status") == "success" else None
    except Exception:
        return None


def _elo_update(winner_elo: float, loser_elo: float, k: int = ELO_K_FACTOR):
    """Elo calculation (mirrors training.ipynb)."""
    exp = 1 / (1 + 10 ** ((loser_elo - winner_elo) / 400))
    return winner_elo + k * (1 - exp), loser_elo + k * (0 - (1 - exp))


def _parse_margin(status: str):
    """Parse 'won by X runs/wkts' from status string."""
    r = re.search(r"won by (\d+) run", status, re.I)
    w = re.search(r"won by (\d+) wkt", status, re.I)
    return (float(r.group(1)), 0.0) if r else (0.0, float(w.group(1))) if w else (0.0, 0.0)


def _extract_match_num(name: str) -> int:
    m = re.search(r"(\d+)(?:st|nd|rd|th) Match", name)
    return int(m.group(1)) if m else 0


@st.cache_data(ttl=3600, show_spinner=False)
def check_for_new_matches() -> dict:
    """
    Check CricAPI for completed IPL 2026 matches not yet in our data.
    Cached for 1 hour to avoid burning API hits on every page reload.
    Returns {new_count, last_updated, api_available}.
    """
    result = {"new_count": 0, "last_updated": None, "api_available": False}
    if not CRICAPI_KEY:
        return result

    # Load processed IDs
    processed_ids = set()
    if UPDATE_LOG_PATH.exists():
        try:
            with open(UPDATE_LOG_PATH) as f:
                log_data = json.load(f)
                processed_ids = set(log_data.get("processed_match_ids", []))
                result["last_updated"] = log_data.get("last_updated")
        except Exception:
            pass

    # Fetch series info (1 API hit)
    data = _cricapi_get("series_info", {"id": IPL_2026_SERIES_ID})
    if not data:
        return result

    result["api_available"] = True
    match_list = data["data"].get("matchList", [])

    # Deduplicate and find new completed matches
    seen = set()
    for m in match_list:
        if m.get("matchEnded") and m["id"] not in seen and m["id"] not in processed_ids:
            seen.add(m["id"])
            result["new_count"] += 1

    return result


def run_live_update(alias_map: dict) -> int:
    """
    Fetch new IPL 2026 results, update CSV + scores, retrain model.
    Returns number of new matches added.
    """
    processed_ids = set()
    if UPDATE_LOG_PATH.exists():
        try:
            with open(UPDATE_LOG_PATH) as f:
                processed_ids = set(json.load(f).get("processed_match_ids", []))
        except Exception:
            pass

    data = _cricapi_get("series_info", {"id": IPL_2026_SERIES_ID})
    if not data:
        return 0

    match_list = data["data"].get("matchList", [])
    seen = set()
    new_matches = []
    for m in match_list:
        if m.get("matchEnded") and m["id"] not in seen and m["id"] not in processed_ids:
            seen.add(m["id"])
            new_matches.append(m)

    if not new_matches:
        return 0

    new_matches.sort(key=lambda x: x["date"])
    csv_rows = []
    new_scores = []

    for m in new_matches:
        detail = _cricapi_get("match_info", {"id": m["id"]})
        if not detail or not detail.get("data", {}).get("matchWinner"):
            processed_ids.add(m["id"])
            continue

        d = detail["data"]
        match_num = _extract_match_num(d.get("name", ""))
        teams = d["teams"]
        venue = d.get("venue", "")
        city = venue.split(",")[-1].strip() if "," in venue else venue.split(" ")[0]
        toss_raw = d.get("tossWinner", "")
        toss_decision = d.get("tossChoice", "")
        if toss_decision == "bowl":
            toss_decision = "field"

        toss_winner = ""
        for t in teams:
            if t.lower() == toss_raw.lower():
                toss_winner = t
                break

        winner_name = d.get("matchWinner", "")
        runs, wkts = _parse_margin(d.get("status", ""))

        row = {
            "match_id": 2026000 + match_num,
            "season_id": 2026, "balls_per_over": 6, "city": city,
            "date": d.get("date", ""), "event_name": "Indian Premier League",
            "match_number": float(match_num), "gender": "male",
            "match_type": "T20", "format": "T20", "overs": 20,
            "season": 2026, "team_type": "club", "venue": venue,
            "toss_winner": toss_winner, "team1": teams[0], "team2": teams[1],
            "toss_decision": toss_decision, "winner": winner_name,
            "win_by_runs": runs if runs else "",
            "win_by_wickets": wkts if wkts else "",
            "player_of_match": "", "result": "win",
        }
        csv_rows.append(row)

        # Store scores for NRR — use innings order, not API inning names
        api_innings = d.get("score", [])
        clean_innings = []
        for idx, inning in enumerate(api_innings):
            # Use teams list + order to determine batting team (1st inn = batting first)
            # Resolve from inning name, fallback to order-based assignment
            raw_name = inning.get("inning", "").replace(" Inning 1", "").replace(" Inning 2", "")
            resolved = _resolve_inning_team(raw_name, teams[0], teams[1])
            # If resolution gives a valid team, use it; otherwise assign by order
            valid_teams = {TEAM_SHORT.get(teams[0], teams[0]), TEAM_SHORT.get(teams[1], teams[1]),
                           teams[0], teams[1]}
            if resolved not in valid_teams:
                resolved = teams[0] if idx == 0 else teams[1]
            clean_innings.append({
                "team": resolved, "runs": inning.get("r", 0),
                "wickets": inning.get("w", 0), "overs": inning.get("o", 0),
            })
        score_entry = {
            "match_num": match_num, "date": d.get("date", ""),
            "team1": teams[0], "team2": teams[1],
            "winner": winner_name, "innings": clean_innings,
        }
        new_scores.append(score_entry)
        processed_ids.add(m["id"])

    if not csv_rows:
        return 0

    # Append to CSV
    pd.DataFrame(csv_rows).to_csv("Datasets/matches.csv", mode="a", header=False, index=False)

    # Save scores
    existing_scores = []
    scores_path = Path("Datasets/ipl_2026_scores.json")
    if scores_path.exists():
        try:
            with open(scores_path) as f:
                existing_scores = json.load(f)
        except Exception:
            pass
    existing_scores.extend(new_scores)
    with open(scores_path, "w") as f:
        json.dump(existing_scores, f, indent=2)

    # Save update log
    with open(UPDATE_LOG_PATH, "w") as f:
        json.dump({
            "processed_match_ids": list(processed_ids),
            "last_updated": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "matches_added": len(csv_rows),
        }, f, indent=2)

    # Retrain model with updated data
    try:
        from retrain_model import retrain, save_artifacts
        result = retrain(quiet=True)
        if result:
            save_artifacts(*result, quiet=True)
    except Exception:
        pass  # Retrain failure is non-critical; incremental Elo update still works

    return len(csv_rows)


# ── Points Table ──────────────────────────────────────────────
# Logic lives in ipl_core.points_table; the app keeps its Streamlit cache + TTL.
@st.cache_data(ttl=3600, show_spinner=False)
def build_points_table() -> pd.DataFrame:
    """Build IPL 2026 points table from scores JSON with proper NRR."""
    return _core_points_table.build_points_table()


# ============================================================
# Load Model & Artifacts (cached so it loads only once)
# ============================================================
def _model_file_hash() -> str:
    """Return a hash of model file modification times to invalidate cache on new artifacts."""
    return _core_artifacts.model_file_hash()


@st.cache_resource
def load_model(_hash=None):
    """Load all saved model artifacts."""
    return _core_artifacts.load_model()


@st.cache_resource
def load_player_stats():
    """Load player stats for lookup."""
    return _core_names.load_player_stats()


@st.cache_resource
def build_name_resolver():
    """Build mappings to resolve full player names to cricsheet format."""
    return _core_names.build_name_resolver()


def build_player_meta_lookup(players_meta):
    """Create a lowercase name -> batting/bowling style lookup."""
    return _core_names.build_player_meta_lookup(players_meta)


# ============================================================
# Helper Functions (same logic as training notebook)
# ============================================================
ROLE_ICONS = {
    "batter": "🏏",
    "bowler": "🎯",
    "all_rounder": "🧰",
}

ROLE_LABELS = {
    "batter": "batter",
    "bowler": "bowler",
    "all_rounder": "all-rounder",
}


def format_player_option_label(
    player,
    overseas_set,
    full_to_cricsheet,
    all_cricsheet_names,
    player_meta_lookup,
    ipl_stats,
    lifetime_stats,
    recommended=False,
):
    """Build the dropdown label with role/overseas/recommendation markers."""
    role = infer_player_role(
        player,
        full_to_cricsheet,
        all_cricsheet_names,
        player_meta_lookup,
        ipl_stats,
        lifetime_stats,
    )

    parts = [player, ROLE_ICONS[role]]
    if player in overseas_set:
        parts.append("🌍")
    if recommended:
        parts.append("⭐")
    return "  ".join(parts)


def format_player_role_text(name, full_to_cricsheet, all_cricsheet_names, player_meta_lookup, ipl_stats, lifetime_stats):
    """Return a compact human-readable role label for a player."""
    role = infer_player_role(
        name,
        full_to_cricsheet,
        all_cricsheet_names,
        player_meta_lookup,
        ipl_stats,
        lifetime_stats,
    )
    return f"{ROLE_ICONS[role]} {ROLE_LABELS[role]}"


# ============================================================
# Supabase — client, auth, prediction history
# ============================================================

def _get_supabase() -> Client:
    """Create a Supabase client, restoring the current user's session if present."""
    url = st.secrets["supabase"]["url"]
    key = st.secrets["supabase"]["anon_key"]
    client = create_client(url, key)
    if st.session_state.get("sb_access_token"):
        try:
            client.auth.set_session(
                st.session_state["sb_access_token"],
                st.session_state["sb_refresh_token"],
            )
        except Exception:
            _clear_auth_session()
    return client


def _clear_auth_session():
    for k in ("sb_access_token", "sb_refresh_token", "sb_user_email", "sb_user_id", "sb_display_name"):
        st.session_state.pop(k, None)


def _store_auth_session(session):
    st.session_state["sb_access_token"] = session.access_token
    st.session_state["sb_refresh_token"] = session.refresh_token
    st.session_state["sb_user_email"] = session.user.email
    st.session_state["sb_user_id"] = str(session.user.id)
    # Fetch display name from user_profiles
    try:
        sb = _get_supabase()
        resp = sb.table("user_profiles").select("display_name").eq("id", str(session.user.id)).single().execute()
        st.session_state["sb_display_name"] = resp.data.get("display_name") or session.user.email.split("@")[0]
    except Exception:
        st.session_state["sb_display_name"] = session.user.email.split("@")[0]


def render_auth_page():
    """Render the login / sign-up page. Returns True when the user is authenticated."""
    st.markdown('<p class="main-title">IPL 2027 Match Predictor</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Sign in to save and load your predictions</p>', unsafe_allow_html=True)
    st.markdown("---")

    col_left, col_center, col_right = st.columns([1, 1.4, 1])
    with col_center:
        tab_login, tab_signup = st.tabs(["Sign In", "Create Account"])

        with tab_login:
            email = st.text_input("Email", key="login_email")
            password = st.text_input("Password", type="password", key="login_password")
            if st.button("Sign In", use_container_width=True, type="primary"):
                if not email or not password:
                    st.error("Enter your email and password.")
                else:
                    try:
                        sb = _get_supabase()
                        resp = sb.auth.sign_in_with_password({"email": email, "password": password})
                        _store_auth_session(resp.session)
                        st.rerun()
                    except Exception as e:
                        st.error(f"Sign-in failed: {e}")

        with tab_signup:
            new_display = st.text_input("Display Name", key="signup_display")
            new_email = st.text_input("Email", key="signup_email")
            new_pass = st.text_input("Password (min 6 chars)", type="password", key="signup_password")
            new_pass2 = st.text_input("Confirm password", type="password", key="signup_password2")
            if st.button("Create Account", use_container_width=True, type="primary"):
                if not new_display or not new_email or not new_pass:
                    st.error("Fill in all fields.")
                elif new_pass != new_pass2:
                    st.error("Passwords do not match.")
                elif len(new_pass) < 6:
                    st.error("Password must be at least 6 characters.")
                else:
                    try:
                        sb = _get_supabase()
                        resp = sb.auth.sign_up({
                            "email": new_email,
                            "password": new_pass,
                            "options": {"data": {"display_name": new_display}},
                        })
                        if resp.session:
                            # Upsert profile with chosen display name
                            sb.auth.set_session(resp.session.access_token, resp.session.refresh_token)
                            sb.table("user_profiles").upsert({
                                "id": str(resp.user.id),
                                "display_name": new_display,
                            }).execute()
                            _store_auth_session(resp.session)
                            st.rerun()
                        else:
                            st.success("Account created! Check your email to confirm, then sign in.")
                    except Exception as e:
                        st.error(f"Sign-up failed: {e}")

    return False  # not yet authenticated — caller should st.stop()


def load_prediction_history() -> list:
    """Return the current user's predictions from Supabase, newest first."""
    if not st.session_state.get("sb_access_token"):
        return []
    try:
        sb = _get_supabase()
        resp = (
            sb.table("predictions")
            .select("*")
            .order("created_at", desc=True)
            .limit(50)
            .execute()
        )
        rows = resp.data or []
        # Normalise to match the shape the rest of the app expects
        for r in rows:
            r.setdefault("timestamp", r.get("created_at", "")[:19])
            r.setdefault("team1_xi", [])
            r.setdefault("team2_xi", [])
        return rows
    except Exception:
        return []


def save_prediction_history(entry: dict):
    """Insert one prediction row for the current user into Supabase."""
    if not st.session_state.get("sb_user_id"):
        return
    try:
        sb = _get_supabase()
        sb.table("predictions").insert({
            "user_id":          st.session_state["sb_user_id"],
            "team1":            entry.get("team1"),
            "team2":            entry.get("team2"),
            "venue":            entry.get("venue"),
            "toss_winner":      entry.get("toss_winner"),
            "toss_decision":    entry.get("toss_decision"),
            "team1_xi":         entry.get("team1_xi", []),
            "team2_xi":         entry.get("team2_xi", []),
            "team1_impact":     entry.get("team1_impact"),
            "team2_impact":     entry.get("team2_impact"),
            "predicted_winner": entry.get("predicted_winner"),
            "t1_prob":          entry.get("t1_prob"),
            "t2_prob":          entry.get("t2_prob"),
        }).execute()
    except Exception:
        pass  # history save is non-critical; don't crash the prediction


def log_prediction_to_excel(entry: dict):
    """Append/update a prediction row in output/IPL_2027_Predictions.xlsx.

    Idempotent: if a row for the same date+team1+team2 already exists, the
    Predicted Win and probability are refreshed; the actual result stays
    whatever was there (filled later by update_matches.py).

    Silently no-ops if openpyxl is missing or the file is locked/missing.
    """
    try:
        from openpyxl import load_workbook
        from pathlib import Path
        import datetime as _dt

        xlsx_path = Path(__file__).resolve().parent / "output" / "IPL_2027_Predictions.xlsx"
        if not xlsx_path.exists():
            return

        wb = load_workbook(xlsx_path)
        if "Predictions Tracker" not in wb.sheetnames:
            return
        ws = wb["Predictions Tracker"]

        # Parse target date (use today if absent)
        ts = entry.get("timestamp")
        try:
            target_date = _dt.datetime.fromisoformat(ts).date() if ts else _dt.date.today()
        except Exception:
            target_date = _dt.date.today()
        target_dt = _dt.datetime(target_date.year, target_date.month, target_date.day)

        t1 = entry.get("team1"); t2 = entry.get("team2")
        predicted = entry.get("predicted_winner")
        t1_prob = entry.get("t1_prob"); t2_prob = entry.get("t2_prob")
        prob_str = f"{predicted} {max(t1_prob or 0, t2_prob or 0)*100:.1f}%"
        toss_w = entry.get("toss_winner")
        toss_d = (entry.get("toss_decision") or "").capitalize()
        venue = entry.get("venue", "")
        # Shorten venue
        venue_short = venue.split(",")[0].strip() if isinstance(venue, str) else venue

        # Find existing row (same date + same team pair, either order)
        target_row = None
        next_empty = None
        for ridx in range(2, ws.max_row + 2):
            d = ws.cell(row=ridx, column=2).value
            r_t1 = ws.cell(row=ridx, column=3).value
            r_t2 = ws.cell(row=ridx, column=4).value
            if d is None and r_t1 is None and r_t2 is None:
                if next_empty is None:
                    next_empty = ridx
                continue
            try:
                d_norm = d.date() if hasattr(d, "date") else d
            except Exception:
                d_norm = d
            if d_norm == target_date and {r_t1, r_t2} == {t1, t2}:
                target_row = ridx
                break

        ridx = target_row or next_empty or (ws.max_row + 1)
        match_no = ws.cell(row=ridx, column=1).value
        if match_no is None:
            # Use max match # + 1 across the sheet
            nums = [c.value for c in ws["A"][1:] if isinstance(c.value, int)]
            match_no = (max(nums) + 1) if nums else 1

        ws.cell(row=ridx, column=1, value=match_no)
        ws.cell(row=ridx, column=2, value=target_dt)
        ws.cell(row=ridx, column=3, value=t1)
        ws.cell(row=ridx, column=4, value=t2)
        ws.cell(row=ridx, column=5, value=venue_short)
        ws.cell(row=ridx, column=6, value=toss_w)
        ws.cell(row=ridx, column=7, value=toss_d)
        ws.cell(row=ridx, column=8, value=predicted)
        # Column 10: predicted probability (extra info col — does not conflict with formulas in I/J/K)
        ws.cell(row=ridx, column=10, value=prob_str)
        # Leave column 9 (Match Result) alone — set later by update script

        wb.save(xlsx_path)
    except PermissionError:
        # File open in Excel — try a sibling file so we don't lose the log
        try:
            from pathlib import Path
            xlsx_path = Path(__file__).resolve().parent / "output" / "IPL_2027_Predictions.xlsx"
            bak = xlsx_path.with_name(xlsx_path.stem + "_live.xlsx")
            if not bak.exists():
                import shutil
                shutil.copy(xlsx_path, bak)
            # Recurse once into the backup
            entry2 = dict(entry); entry2["_target_override"] = str(bak)
            # Inline minimal write to bak
            from openpyxl import load_workbook
            wb = load_workbook(bak)
            ws = wb["Predictions Tracker"]
            nums = [c.value for c in ws["A"][1:] if isinstance(c.value, int)]
            ridx = (max(nums) + 1 if nums else 1) + 1
            import datetime as _dt
            ts = entry.get("timestamp")
            try:
                target_dt = _dt.datetime.fromisoformat(ts) if ts else _dt.datetime.now()
            except Exception:
                target_dt = _dt.datetime.now()
            ws.cell(row=ridx, column=1, value=(max(nums)+1 if nums else 1))
            ws.cell(row=ridx, column=2, value=target_dt)
            ws.cell(row=ridx, column=3, value=entry.get("team1"))
            ws.cell(row=ridx, column=4, value=entry.get("team2"))
            ws.cell(row=ridx, column=5, value=(entry.get("venue","").split(",")[0].strip() if isinstance(entry.get("venue"),str) else entry.get("venue")))
            ws.cell(row=ridx, column=6, value=entry.get("toss_winner"))
            ws.cell(row=ridx, column=7, value=(entry.get("toss_decision") or "").capitalize())
            ws.cell(row=ridx, column=8, value=entry.get("predicted_winner"))
            t1p = entry.get("t1_prob") or 0; t2p = entry.get("t2_prob") or 0
            ws.cell(row=ridx, column=10, value=f"{entry.get('predicted_winner')} {max(t1p,t2p)*100:.1f}%")
            wb.save(bak)
        except Exception:
            pass
    except Exception:
        pass  # never crash the app for logging


# ============================================================
# Auth Gate — show login page if not signed in
# ============================================================
if not st.session_state.get("sb_access_token"):
    render_auth_page()
    st.stop()

# ============================================================
# Load everything
# ============================================================
if not os.path.exists("Models/xgb_model.pkl"):
    st.error("Model not found! Run `training.ipynb` first to train and save the model.")
    st.stop()

model, feature_cols, elo_ratings, alias_map, match_history = load_model(_hash=_model_file_hash())
ipl_stats, lifetime_stats = load_player_stats()
full_to_cricsheet, players_meta = build_name_resolver()
player_meta_lookup = build_player_meta_lookup(players_meta)

# All known cricsheet-format names (for fuzzy matching)
all_cricsheet_names = sorted(set(list(ipl_stats.keys()) + list(lifetime_stats.keys())))

# Load IPL 2027 squads (and overseas flags) for player selection
SQUADS = {}
squads_path = "Datasets/ipl_2027_squads.json"
if os.path.exists(squads_path):
    with open(squads_path, encoding="utf-8") as f:
        _squads_data = json.load(f)
    for code, data in _squads_data["teams"].items():
        SQUADS[code] = data["squad"]
        OVERSEAS_PLAYERS[code] = set(data.get("overseas", []))

# ============================================================
# Auto-update check — fetch new IPL 2026 results if available
# ============================================================
_update_status = check_for_new_matches()
if _update_status["new_count"] > 0 and _update_status["api_available"]:
    with st.spinner(f"Updating {_update_status['new_count']} new match(es) & retraining model..."):
        n = run_live_update(alias_map)
    if n > 0:
        load_model.clear()
        check_for_new_matches.clear()
        build_points_table.clear()
        st.rerun()


# ============================================================
# UI — Header
# ============================================================
st.markdown('<p class="main-title">IPL 2027 Match Predictor</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">XGBoost ML Model trained on 19 seasons of IPL data (2008–2026) — IPL 2027 squads after the Dec 2026 auction</p>', unsafe_allow_html=True)
st.markdown("---")

# ============================================================
# UI — IPL 2026 Points Table
# ============================================================
_points_df = build_points_table()
if not _points_df.empty:
    with st.expander("📊 IPL 2026 Final Points Table", expanded=False):
        # Color code: top 4 qualify
        def _highlight_qualify(row):
            idx = row.name  # 1-based index
            if idx <= 4:
                return ["background-color: rgba(76, 175, 80, 0.15)"] * len(row)
            return [""] * len(row)

        styled = _points_df.style.apply(_highlight_qualify, axis=1).format({
            "NRR": "{:+.3f}",
        })
        st.dataframe(styled, use_container_width=True)
        st.caption("Top 4 teams (highlighted) qualify for playoffs. Updated automatically after each match.")

# ============================================================
# UI — Match Setup (Sidebar)
# ============================================================
with st.sidebar:
    st.header("Match Setup")

    team_names = list(TEAMS.keys())

    team1_name = st.selectbox("Team 1", team_names, index=0)
    team2_name = st.selectbox("Team 2", team_names, index=1)

    if team1_name == team2_name:
        st.warning("Please select two different teams.")
        st.stop()

    venue = st.selectbox("Venue", VENUES)
    toss_winner = st.selectbox("Toss Winner", [team1_name, team2_name])
    toss_decision = st.selectbox("Toss Decision", ["field", "bat"])

    st.markdown("---")
    st.caption("Select the Playing XI and projected impact player for each team.")

    st.markdown("---")
    display = st.session_state.get("sb_display_name") or st.session_state.get("sb_user_email", "")
    st.caption(f"👤 **{display}**  \n{st.session_state.get('sb_user_email', '')}")
    if st.button("Sign Out", use_container_width=True):
        try:
            _get_supabase().auth.sign_out()
        except Exception:
            pass
        _clear_auth_session()
        st.rerun()

    # Data freshness indicator
    st.markdown("---")
    _ipl2026_count = sum(1 for m in match_history if m.get("venue", "") and True)
    _last_update = _update_status.get("last_updated")
    if _last_update:
        try:
            _ts = datetime.datetime.fromisoformat(_last_update)
            _ago = datetime.datetime.now(datetime.timezone.utc) - _ts
            _hrs = int(_ago.total_seconds() // 3600)
            _time_str = f"{_hrs}h ago" if _hrs > 0 else "just now"
        except Exception:
            _time_str = "unknown"
    else:
        _time_str = "never"
    # Count only 2026 matches in history
    _m2026 = sum(1 for m in match_history if True) - 1146  # 1146 = pre-2026 historical matches
    st.caption(f"📊 **Live Data:** {max(0, _m2026)} IPL 2026 matches · Updated {_time_str}")
    if st.button("🔄 Refresh Match Data", use_container_width=True, key="refresh_data"):
        check_for_new_matches.clear()
        load_model.clear()
        build_points_table.clear()
        st.rerun()

# ============================================================
# UI — Playing XI Input
# ============================================================
team1_code = TEAMS[team1_name]
team2_code = TEAMS[team2_name]
toss_winner_code = TEAMS[toss_winner]
team1_bats_first = team_bats_first(team1_code, toss_winner_code, toss_decision)
team2_bats_first = team_bats_first(team2_code, toss_winner_code, toss_decision)

col_xi1, col_xi2 = st.columns(2)

# Get squad lists for selected teams
squad1 = SQUADS.get(team1_code, [])
squad2 = SQUADS.get(team2_code, [])
overseas1 = OVERSEAS_PLAYERS.get(team1_code, set())
overseas2 = OVERSEAS_PLAYERS.get(team2_code, set())


def render_xi_selector(col, team_name, team_code, squad, overseas_set, bats_first, key_suffix):
    """Render the Playing XI + impact player selector with overseas tracking."""
    with col:
        logo_path = f"{LOGO_DIR}/{team_code}.png"
        c_logo, c_name = st.columns([0.3, 2])
        if os.path.exists(logo_path):
            c_logo.image(logo_path, width=55)
        c_name.subheader(team_name)
        st.caption("Icons: 🏏 batter · 🎯 bowler · 🧰 all-rounder · 🌍 overseas")

        if squad:
            # Format options: add flag for overseas players
            display_options = [
                format_player_option_label(
                    p,
                    overseas_set,
                    full_to_cricsheet,
                    all_cricsheet_names,
                    player_meta_lookup,
                    ipl_stats,
                    lifetime_stats,
                )
                for p in squad
            ]
            option_map = dict(zip(display_options, squad))  # display -> real name
            reverse_map = {v: k for k, v in option_map.items()}  # real name -> display label

            # Apply any pending XI load (triggered by "Load from previous" button on prior render)
            _pending_xi_key = f"_pending_xi_{key_suffix}"
            if st.session_state.get(_pending_xi_key):
                _labels = [reverse_map[p] for p in st.session_state[_pending_xi_key] if p in reverse_map]
                if _labels:
                    st.session_state[f"xi_{key_suffix}_select"] = _labels
                del st.session_state[_pending_xi_key]

            # --- Load from previous prediction ---
            _history = load_prediction_history()
            _relevant = [
                p for p in _history
                if p.get("team1") == team_code or p.get("team2") == team_code
            ]
            if _relevant:
                with st.expander("📂 Load XI from previous prediction"):
                    _opts = [
                        f"#{p['id']}  {p.get('timestamp','')[:10]}  {p.get('team1','?')} vs {p.get('team2','?')}  →  {p.get('predicted_winner','?')} ({p.get('t1_prob' if p.get('team1')==team_code else 't2_prob', 0)*100:.0f}%)"
                        for p in _relevant
                    ]
                    _sel_idx = st.selectbox(
                        "Pick a past prediction",
                        range(len(_opts)),
                        format_func=lambda i: _opts[i],
                        key=f"_load_sel_{key_suffix}",
                    )
                    if st.button("Load this XI", key=f"_load_btn_{key_suffix}"):
                        _pred = _relevant[_sel_idx]
                        _xi_key = "team1_xi" if _pred.get("team1") == team_code else "team2_xi"
                        _imp_key = "team1_impact" if _pred.get("team1") == team_code else "team2_impact"
                        st.session_state[_pending_xi_key] = _pred.get(_xi_key, [])
                        _imp = _pred.get(_imp_key)
                        if _imp:
                            st.session_state[f"_pending_impact_{key_suffix}"] = _imp
                        st.rerun()

            selected_display = st.multiselect(
                f"Select Playing XI ({team_code})",
                options=display_options,
                default=[],
                max_selections=11,
                key=f"xi_{key_suffix}_select",
            )
            selected_real = [option_map[d] for d in selected_display]

            # Count overseas in selection
            overseas_count = sum(1 for p in selected_real if p in overseas_set)
            indian_count = len(selected_real) - overseas_count

            # Status line
            status_parts = []
            status_parts.append(f"{len(selected_real)}/11 players")
            if overseas_count > 4:
                status_parts.append(f"⚠️ {overseas_count}/4 overseas (max 4!)")
            else:
                status_parts.append(f"🌍 {overseas_count}/4 overseas")
            status_parts.append(f"🇮🇳 {indian_count} Indian")

            if overseas_count > 4:
                st.error(f"Too many overseas players! You selected {overseas_count} — maximum is 4.")
            else:
                st.caption(" · ".join(status_parts))

            strategy_text = "bowling impact while defending" if bats_first else "batting impact while chasing"
            st.caption(f"Impact player model: {strategy_text}.")

            if len(selected_real) != 11:
                st.selectbox(
                    f"Projected Impact Player ({team_code})",
                    options=["Complete the Playing XI first"],
                    index=0,
                    disabled=True,
                    key=f"impact_{key_suffix}_select",
                )
                return selected_real, overseas_count, None

            recommended_player = recommend_impact_player(
                selected_real,
                squad,
                overseas_set,
                bats_first,
                ipl_stats,
                lifetime_stats,
                full_to_cricsheet,
                all_cricsheet_names,
            )

            bench_players = [p for p in squad if p not in selected_real]
            display_options = ["None"]
            option_map = {"None": None}

            for player in bench_players:
                label = format_player_option_label(
                    player,
                    overseas_set,
                    full_to_cricsheet,
                    all_cricsheet_names,
                    player_meta_lookup,
                    ipl_stats,
                    lifetime_stats,
                    recommended=(player == recommended_player),
                )
                display_options.append(label)
                option_map[label] = player

            default_label = "None"
            if recommended_player:
                default_label = next(
                    (label for label, player in option_map.items() if player == recommended_player),
                    "None",
                )

            # Apply pending impact player load from "Load from previous"
            _pending_impact_key = f"_pending_impact_{key_suffix}"
            if st.session_state.get(_pending_impact_key):
                _imp_name = st.session_state[_pending_impact_key]
                _imp_label = next(
                    (lbl for lbl, p in option_map.items() if p == _imp_name),
                    None,
                )
                if _imp_label and _imp_label in display_options:
                    default_label = _imp_label
                del st.session_state[_pending_impact_key]

            selected_impact_display = st.selectbox(
                f"Projected Impact Player ({team_code})",
                options=display_options,
                index=display_options.index(default_label),
                key=f"impact_{key_suffix}_select",
                help="One projected substitute from the bench. The app models this player as a batting boost while chasing or a bowling boost while defending.",
            )
            selected_impact = option_map[selected_impact_display]

            if selected_impact and selected_impact in overseas_set and overseas_count >= 4:
                st.error("Overseas impact player not allowed when the starting XI already has 4 overseas players.")
            elif selected_impact:
                try:
                    selected_xi = selected_real
                    resolved_xi = [
                        resolved_name
                        for resolved_name, _ in [
                            resolve_player_name(n, full_to_cricsheet, all_cricsheet_names) for n in selected_xi
                        ]
                        if resolved_name is not None
                    ]
                    resolved_impact, _ = resolve_player_name(selected_impact, full_to_cricsheet, all_cricsheet_names)
                    phase = "bowling" if bats_first else "batting"
                    result = apply_impact_substitution(
                        resolved_xi,
                        resolved_impact,
                        phase,
                        ipl_stats,
                        lifetime_stats,
                    )
                    if result["used"]:
                        st.markdown(
                            f"<div style='background:#0d1117;border-left:3px solid #f0883e;padding:8px;border-radius:4px;color:#e6edf3;'>⚡ {selected_impact} will replace {result['replaced_player']} in the {phase} phase</div>",
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f"<div style='background:#0d1117;border-left:3px solid #30363d;padding:8px;border-radius:4px;color:#8b949e;'>ℹ️ {selected_impact} selected — current XI already outperforms in the {phase} phase, no swap projected</div>",
                            unsafe_allow_html=True,
                        )
                except Exception:
                    pass
                role_text = format_player_role_text(
                    selected_impact,
                    full_to_cricsheet,
                    all_cricsheet_names,
                    player_meta_lookup,
                    ipl_stats,
                    lifetime_stats,
                )
                strategy_text = "bowling impact while defending" if bats_first else "batting impact while chasing"
                st.caption(f"Projected impact player: {selected_impact} ({role_text}). Model context: {strategy_text}.")

            return selected_real, overseas_count, selected_impact
        else:
            xi_text = st.text_area(
                f"Playing XI — {team_code}",
                height=280,
                placeholder="Player 1\nPlayer 2\n...",
                label_visibility="collapsed",
            )
            xi = [n.strip() for n in xi_text.strip().split("\n") if n.strip()]
            impact_text = st.text_input(
                f"Projected Impact Player ({team_code})",
                key=f"impact_{key_suffix}_text",
                help="Optional when squad auto-fill is unavailable.",
            ).strip()
            return xi, 0, impact_text or None


team1_xi, t1_overseas_count, team1_impact = render_xi_selector(
    col_xi1, team1_name, team1_code, squad1, overseas1, team1_bats_first, "1"
)
team2_xi, t2_overseas_count, team2_impact = render_xi_selector(
    col_xi2, team2_name, team2_code, squad2, overseas2, team2_bats_first, "2"
)

# ============================================================
# UI — Predict Button
# ============================================================
st.markdown("")
col_btn_left, col_btn, col_btn_right = st.columns([2, 1, 2])
with col_btn:
    predict_clicked = st.button("Predict Winner", use_container_width=True, type="primary")

# ============================================================
# Validation & Prediction
# ============================================================
if predict_clicked:
    # Validate XI
    errors = []
    if len(team1_xi) == 0:
        errors.append(f"Enter Playing XI for {team1_name}")
    elif len(team1_xi) != 11:
        errors.append(f"{team1_name}: selected {len(team1_xi)} players (need exactly 11)")
    if t1_overseas_count > 4:
        errors.append(f"{team1_name}: {t1_overseas_count} overseas players selected (max 4 allowed)")
    if team1_impact and team1_impact in overseas1 and t1_overseas_count >= 4:
        errors.append(f"{team1_name}: overseas impact player not allowed when the starting XI already has 4 overseas players")
    if len(team2_xi) == 0:
        errors.append(f"Enter Playing XI for {team2_name}")
    elif len(team2_xi) != 11:
        errors.append(f"{team2_name}: selected {len(team2_xi)} players (need exactly 11)")
    if t2_overseas_count > 4:
        errors.append(f"{team2_name}: {t2_overseas_count} overseas players selected (max 4 allowed)")
    if team2_impact and team2_impact in overseas2 and t2_overseas_count >= 4:
        errors.append(f"{team2_name}: overseas impact player not allowed when the starting XI already has 4 overseas players")

    if errors:
        for err in errors:
            st.error(err)
        st.stop()

    # --- Resolve player names ---
    # Convert full names (e.g. "Virat Kohli") to cricsheet format ("V Kohli")
    resolved_t1 = []
    resolved_t2 = []
    resolved_names_t1 = []  # for display
    resolved_names_t2 = []
    unknown_t1 = []
    unknown_t2 = []
    impact_resolutions = []

    for name in team1_xi:
        resolved, found = resolve_player_name(name, full_to_cricsheet, all_cricsheet_names)
        resolved_t1.append(resolved)
        if not found:
            unknown_t1.append(name)
        elif resolved != name:
            resolved_names_t1.append(f"{name} -> **{resolved}**")

    for name in team2_xi:
        resolved, found = resolve_player_name(name, full_to_cricsheet, all_cricsheet_names)
        resolved_t2.append(resolved)
        if not found:
            unknown_t2.append(name)
        elif resolved != name:
            resolved_names_t2.append(f"{name} -> **{resolved}**")

    resolved_t1_impact = None
    if team1_impact:
        resolved_t1_impact, found = resolve_player_name(team1_impact, full_to_cricsheet, all_cricsheet_names)
        if not found:
            unknown_t1.append(team1_impact)
        elif resolved_t1_impact != team1_impact:
            impact_resolutions.append(f"**{team1_code}** impact: {team1_impact} -> **{resolved_t1_impact}**")

    resolved_t2_impact = None
    if team2_impact:
        resolved_t2_impact, found = resolve_player_name(team2_impact, full_to_cricsheet, all_cricsheet_names)
        if not found:
            unknown_t2.append(team2_impact)
        elif resolved_t2_impact != team2_impact:
            impact_resolutions.append(f"**{team2_code}** impact: {team2_impact} -> **{resolved_t2_impact}**")

    # Show name resolutions
    if resolved_names_t1:
        st.info(f"**{team1_code}** name matches: " + ", ".join(resolved_names_t1))
    if resolved_names_t2:
        st.info(f"**{team2_code}** name matches: " + ", ".join(resolved_names_t2))
    if impact_resolutions:
        st.info(" | ".join(impact_resolutions))

    if unknown_t1:
        st.warning(f"**{team1_code}** — unknown players (using defaults): {', '.join(unknown_t1)}")
    if unknown_t2:
        st.warning(f"**{team2_code}** — unknown players (using defaults): {', '.join(unknown_t2)}")

    # Capture original squad display names before overwriting with cricsheet names
    original_t1_xi = list(team1_xi)
    original_t2_xi = list(team2_xi)

    # Use resolved names for prediction
    team1_xi = resolved_t1
    team2_xi = resolved_t2

    # Run prediction
    toss_winner_code = TEAMS[toss_winner]
    result = predict_match(
        team1_code, team2_code, venue, toss_winner_code, toss_decision,
        team1_xi, team2_xi, model, feature_cols, elo_ratings, match_history,
        ipl_stats, lifetime_stats,
        team1_impact_player=resolved_t1_impact,
        team2_impact_player=resolved_t2_impact,
    )

    t1_prob = result["t1_prob"]
    t2_prob = result["t2_prob"]
    winner_name = team1_name if t1_prob > 0.5 else team2_name
    winner_code = team1_code if t1_prob > 0.5 else team2_code
    winner_prob = max(t1_prob, t2_prob)

    # Save prediction to Supabase + local Excel log
    _pred_entry = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "team1": team1_code,
        "team2": team2_code,
        "venue": venue,
        "toss_winner": toss_winner_code,
        "toss_decision": toss_decision,
        "team1_xi": original_t1_xi,
        "team2_xi": original_t2_xi,
        "team1_impact": team1_impact,
        "team2_impact": team2_impact,
        "predicted_winner": winner_code,
        "t1_prob": round(float(t1_prob), 3),
        "t2_prob": round(float(t2_prob), 3),
    }
    save_prediction_history(_pred_entry)
    log_prediction_to_excel(_pred_entry)

    st.markdown("---")

    # --- Winner Announcement ---
    st.markdown(f"""
    <div class="winner-box">
        <div class="winner-label">Predicted Winner</div>
        <div class="winner-name">{winner_name}</div>
        <div style="color: #b7e4c7; font-size: 1.2rem; margin-top: 8px;">
            {winner_prob:.1%} confidence
        </div>
    </div>
    """, unsafe_allow_html=True)

    # --- Probability Bar ---
    st.markdown(f"""
    <div style="display: flex; align-items: center; gap: 10px; margin: 10px 0;">
        <span style="width: 60px; text-align: right; font-weight: 600;">{team1_code}</span>
        <div class="prob-bar" style="flex: 1;">
            <div class="prob-t1" style="width: {t1_prob*100:.1f}%;">{t1_prob:.1%}</div>
            <div class="prob-t2" style="width: {t2_prob*100:.1f}%;">{t2_prob:.1%}</div>
        </div>
        <span style="width: 60px; font-weight: 600;">{team2_code}</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Impact Player Assumptions")
    st.caption("The app projects one bench substitute per team. Batting-first teams get a bowling-impact lens; chasing teams get a batting-impact lens.")

    def render_impact_card(col, team_name, team_code, profile):
        with col:
            phase_key = "bowling_phase" if profile["strategy"] == "bowling" else "batting_phase"
            phase_label = "Bowling swap while defending" if profile["strategy"] == "bowling" else "Batting swap while chasing"
            impact_name = profile["impact_player"] or "No impact player selected"
            role_text = None
            if profile["impact_player"]:
                role_text = format_player_role_text(
                    profile["impact_player"],
                    full_to_cricsheet,
                    all_cricsheet_names,
                    player_meta_lookup,
                    ipl_stats,
                    lifetime_stats,
                )

            if profile["used"]:
                phase_profile = profile[phase_key]
                if profile["strategy"] == "bowling":
                    delta_text = (
                        f"Bowling economy {profile['baseline']['bowling_econ']:.2f} -> "
                        f"{profile['effective']['bowling_econ']:.2f}"
                    )
                else:
                    delta_text = (
                        f"Bat SR {profile['baseline']['batting_sr']:.1f} -> {profile['effective']['batting_sr']:.1f} "
                        f"and Avg Runs {profile['baseline']['avg_runs']:.1f} -> {profile['effective']['avg_runs']:.1f}"
                    )
                body_text = (
                    f"Selected player: {impact_name}"
                    f"{f' ({role_text})' if role_text else ''}. "
                    f"{impact_name} replaces {phase_profile['replaced_player']} in the projected "
                    f"{phase_label.lower()} scenario. {delta_text}."
                )
                tone_color = "#58a6ff"
            elif profile["impact_player"]:
                body_text = (
                    f"Selected player: {impact_name}"
                    f"{f' ({role_text})' if role_text else ''}. "
                    f"The current XI still projects stronger for "
                    f"{phase_label.lower()}, so the baseline XI was kept."
                )
                tone_color = "#f7c948"
            else:
                body_text = "No impact player selected. Prediction uses the Playing XI as entered."
                tone_color = "#8b949e"

            st.markdown(f"""
            <div style="background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 16px; margin: 8px 0;">
                <div style="font-size: 0.8rem; text-transform: uppercase; letter-spacing: 1px; color: #8b949e;">
                    {team_code} Impact Plan
                </div>
                <div style="font-size: 1.05rem; font-weight: 700; color: {tone_color}; margin-top: 4px;">
                    {phase_label}
                </div>
                <div style="font-size: 0.85rem; color: #e6edf3; margin-top: 8px;">
                    {body_text}
                </div>
            </div>
            """, unsafe_allow_html=True)

    impact_col1, impact_col2 = st.columns(2)
    render_impact_card(impact_col1, team1_name, team1_code, result["team1_impact"])
    render_impact_card(impact_col2, team2_name, team2_code, result["team2_impact"])

    # --- Visual Charts ---
    chart_col1, chart_col2 = st.columns(2)

    # ---- Chart 1: Radar Chart ----
    with chart_col1:
        # Normalize values to 0-100 scale for radar
        def norm(val, low, high):
            return max(0, min(100, (val - low) / (high - low) * 100))

        categories = ['Strength', 'Form', 'Head-to-Head', 'Batting', 'Bowling', 'Experience']
        t1_vals = [
            norm(result['t1_elo'], 1350, 1650),
            result['t1_form'] * 100,
            (result['h2h_t1_wins'] / max(result['h2h_t1_wins'] + result['h2h_t2_wins'], 1)) * 100,
            norm(result['t1_bat_sr'], 100, 160),
            norm(12 - result['t1_bowl_econ'], 0, 6) * 100 / 100,   # invert: lower econ = higher score
            norm(result['t1_exp'], 0, 200),
        ]
        t2_vals = [
            norm(result['t2_elo'], 1350, 1650),
            result['t2_form'] * 100,
            (result['h2h_t2_wins'] / max(result['h2h_t1_wins'] + result['h2h_t2_wins'], 1)) * 100,
            norm(result['t2_bat_sr'], 100, 160),
            norm(12 - result['t2_bowl_econ'], 0, 6) * 100 / 100,
            norm(result['t2_exp'], 0, 200),
        ]

        # Close the radar polygon
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        t1_vals_plot = t1_vals + [t1_vals[0]]
        t2_vals_plot = t2_vals + [t2_vals[0]]
        angles += [angles[0]]

        fig_radar, ax_radar = plt.subplots(figsize=(4, 4), subplot_kw=dict(polar=True))
        fig_radar.patch.set_facecolor('#0d1117')
        ax_radar.set_facecolor('#0d1117')

        ax_radar.plot(angles, t1_vals_plot, 'o-', linewidth=2, color='#2196F3', label=team1_code, markersize=5)
        ax_radar.fill(angles, t1_vals_plot, alpha=0.15, color='#2196F3')
        ax_radar.plot(angles, t2_vals_plot, 'o-', linewidth=2, color='#FF5722', label=team2_code, markersize=5)
        ax_radar.fill(angles, t2_vals_plot, alpha=0.15, color='#FF5722')

        ax_radar.set_xticks(angles[:-1])
        ax_radar.set_xticklabels(categories, size=8, color='#8b949e')
        ax_radar.set_ylim(0, 100)
        ax_radar.set_yticks([25, 50, 75])
        ax_radar.set_yticklabels([])
        ax_radar.spines['polar'].set_color('#30363d')
        ax_radar.grid(color='#30363d', linewidth=0.5)
        ax_radar.tick_params(colors='#8b949e')

        leg = ax_radar.legend(loc='upper right', bbox_to_anchor=(1.25, 1.12), fontsize=9,
                              facecolor='#161b22', edgecolor='#30363d', labelcolor='#e6edf3')

        st.pyplot(fig_radar, use_container_width=True)
        plt.close(fig_radar)
        st.caption("*Team comparison across 6 key dimensions — larger area = stronger.*")

    # ---- Chart 2: Factor Scorecard (matplotlib) ----
    with chart_col2:
        def factor_winner(t1_val, t2_val, higher_is_better=True, threshold=0.02):
            diff = abs(t1_val - t2_val)
            max_val = max(abs(t1_val), abs(t2_val), 1)
            if diff / max_val < threshold:
                return 0
            if higher_is_better:
                return 1 if t1_val > t2_val else 2
            else:
                return 1 if t1_val < t2_val else 2

        scorecard = [
            ("Strength", factor_winner(result['t1_elo'], result['t2_elo'])),
            ("Form", factor_winner(result['t1_form'], result['t2_form'])),
            ("Head-to-Head", factor_winner(result['h2h_t1_wins'], result['h2h_t2_wins'])),
            ("Venue Record", factor_winner(result['t1_venue_wr'], result['t2_venue_wr'])),
            ("Home Ground", factor_winner(result['t1_home'], result['t2_home'])),
            ("Batting", factor_winner(result['t1_bat_sr'], result['t2_bat_sr'])),
            ("Bowling", factor_winner(result['t1_bowl_econ'], result['t2_bowl_econ'], higher_is_better=False)),
            ("Experience", factor_winner(result['t1_exp'], result['t2_exp'])),
        ]

        t1_score = sum(1 for _, w in scorecard if w == 1)
        t2_score = sum(1 for _, w in scorecard if w == 2)

        factors = [s[0] for s in scorecard]
        winners = [s[1] for s in scorecard]
        n = len(factors)

        fig_sc, ax_sc = plt.subplots(figsize=(4, 4.5))
        fig_sc.patch.set_facecolor('#0d1117')
        ax_sc.set_facecolor('#0d1117')

        # Title row
        ax_sc.text(0.15, n + 0.8, team1_code, fontsize=12, fontweight='bold',
                   color='#2196F3', ha='center', transform=ax_sc.transData)
        ax_sc.text(0.5, n + 0.8, 'Factor Scorecard', fontsize=8,
                   color='#8b949e', ha='center', transform=ax_sc.transData)
        ax_sc.text(0.85, n + 0.8, team2_code, fontsize=12, fontweight='bold',
                   color='#FF5722', ha='center', transform=ax_sc.transData)

        for i, (fname, winner) in enumerate(scorecard):
            y = n - 1 - i

            # Factor label (center)
            ax_sc.text(0.5, y, fname, fontsize=9, color='#c9d1d9',
                       ha='center', va='center')

            # Dots
            if winner == 1:
                c1, c2 = '#2196F3', '#30363d'
            elif winner == 2:
                c1, c2 = '#30363d', '#FF5722'
            else:
                c1, c2 = '#f7c948', '#f7c948'

            ax_sc.scatter(0.15, y, s=120, color=c1, zorder=5)
            ax_sc.scatter(0.85, y, s=120, color=c2, zorder=5)

            # Separator line
            if i < n - 1:
                ax_sc.axhline(y=y - 0.5, color='#21262d', linewidth=0.5)

        # Score summary at bottom
        ax_sc.axhline(y=-1.0, color='#30363d', linewidth=1)
        ax_sc.text(0.15, -1.6, str(t1_score), fontsize=18, fontweight='bold',
                   color='#2196F3', ha='center', va='center')
        ax_sc.text(0.5, -1.6, f"{t1_score}  -  {t2_score}", fontsize=9,
                   color='#8b949e', ha='center', va='center')
        ax_sc.text(0.85, -1.6, str(t2_score), fontsize=18, fontweight='bold',
                   color='#FF5722', ha='center', va='center')

        ax_sc.set_xlim(-0.05, 1.05)
        ax_sc.set_ylim(-2.5, n + 1.3)
        ax_sc.axis('off')

        plt.tight_layout()
        st.pyplot(fig_sc, use_container_width=True)
        plt.close(fig_sc)
        st.caption("*Colored dot = who has the edge on each factor. Yellow = even.*")

    # --- Why This Team Wins ---
    st.markdown("### Why this prediction?")
    st.caption("Here's what the model looked at — plain-English breakdown of the key factors, including the projected impact-player swap.")

    # Helper: build a comparison bar HTML
    def compare_bar(label, t1_val, t2_val, t1_code, t2_code, higher_is_better=True, fmt=".0f"):
        """Render a visual comparison bar with plain-English verdict."""
        if higher_is_better:
            t1_better = t1_val >= t2_val
        else:
            t1_better = t1_val <= t2_val

        edge_team = t1_code if t1_better else t2_code
        edge_color = "#2196F3" if t1_better else "#FF5722"
        fade_color = "#8b949e"

        # Compute bar widths (normalize to percentages)
        total = abs(t1_val) + abs(t2_val)
        t1_pct = (abs(t1_val) / total * 100) if total > 0 else 50
        t2_pct = 100 - t1_pct

        # Plain-English verdict
        diff = abs(t1_val - t2_val)
        if diff < 0.01 * max(abs(t1_val), abs(t2_val), 1):
            verdict = "Even"
            verdict_color = "#8b949e"
        elif diff < 0.1 * max(abs(t1_val), abs(t2_val), 1):
            verdict = f"Slight edge {edge_team}"
            verdict_color = edge_color
        else:
            verdict = f"{edge_team} has the edge"
            verdict_color = edge_color

        return f"""
        <div style="margin: 14px 0;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                <span style="font-size: 0.85rem; color: #e6edf3; font-weight: 600;">{label}</span>
                <span style="font-size: 0.75rem; color: {verdict_color}; font-weight: 600;">{verdict}</span>
            </div>
            <div style="display: flex; align-items: center; gap: 8px;">
                <span style="width: 42px; text-align: right; font-size: 0.8rem; font-weight: 700;
                             color: {'#2196F3' if t1_better else fade_color};">{t1_code}</span>
                <div style="flex: 1; display: flex; height: 26px; border-radius: 6px; overflow: hidden; background: #21262d;">
                    <div style="width: {t1_pct}%; background: {'#2196F3' if t1_better else '#3a4150'};
                                display: flex; align-items: center; justify-content: center;
                                font-size: 0.75rem; font-weight: 700; color: white;">
                        {t1_val:{fmt}}</div>
                    <div style="width: {t2_pct}%; background: {'#FF5722' if not t1_better else '#3a4150'};
                                display: flex; align-items: center; justify-content: center;
                                font-size: 0.75rem; font-weight: 700; color: white;">
                        {t2_val:{fmt}}</div>
                </div>
                <span style="width: 42px; font-size: 0.8rem; font-weight: 700;
                             color: {'#FF5722' if not t1_better else fade_color};">{t2_code}</span>
            </div>
        </div>
        """

    # ----- Section 1: Team Strength -----
    st.markdown("""
    <div style="background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 20px; margin: 10px 0;">
        <div style="font-size: 1.1rem; font-weight: 700; color: #e6edf3; margin-bottom: 4px;">
            Team Strength & Track Record
        </div>
        <div style="font-size: 0.8rem; color: #8b949e; margin-bottom: 14px;">
            How strong are these teams based on their overall history?
        </div>
    """, unsafe_allow_html=True)

    # Elo — explain it
    elo_diff = result['t1_elo'] - result['t2_elo']
    if abs(elo_diff) < 30:
        elo_verdict = "Both teams are evenly matched in overall strength."
    elif elo_diff > 0:
        elo_verdict = f"{team1_name} is the stronger team historically."
    else:
        elo_verdict = f"{team2_name} is the stronger team historically."

    st.markdown(
        compare_bar("Overall Strength", result['t1_elo'], result['t2_elo'],
                     team1_code, team2_code, higher_is_better=True, fmt=".0f"),
        unsafe_allow_html=True,
    )
    st.caption(f"*{elo_verdict} (Based on Elo rating — a score that goes up when you win and down when you lose.)*")

    # Form
    t1_f = result['t1_form']
    t2_f = result['t2_form']
    form_parts = []
    if t1_f >= 0.6:
        form_parts.append(f"{team1_code} won {t1_f:.0%} of their last 5 — on a hot streak!")
    elif t1_f <= 0.2:
        form_parts.append(f"{team1_code} won only {t1_f:.0%} of their last 5 — struggling lately.")
    if t2_f >= 0.6:
        form_parts.append(f"{team2_code} won {t2_f:.0%} of their last 5 — on a hot streak!")
    elif t2_f <= 0.2:
        form_parts.append(f"{team2_code} won only {t2_f:.0%} of their last 5 — struggling lately.")
    if not form_parts:
        form_parts.append("Both teams have had a mixed run recently.")

    st.markdown(
        compare_bar("Recent Form (last 5 matches)", t1_f * 100, t2_f * 100,
                     team1_code, team2_code, higher_is_better=True, fmt=".0f"),
        unsafe_allow_html=True,
    )
    st.caption(f"*{' '.join(form_parts)} (Win % in their last 5 matches.)*")

    # H2H
    h2h_t1 = result['h2h_t1_wins']
    h2h_t2 = result['h2h_t2_wins']
    h2h_total = h2h_t1 + h2h_t2
    if h2h_total == 0:
        h2h_text = "These teams haven't played each other before!"
    elif h2h_t1 > h2h_t2:
        h2h_text = f"{team1_name} leads {h2h_t1}-{h2h_t2} in {h2h_total} meetings — they have the psychological edge."
    elif h2h_t2 > h2h_t1:
        h2h_text = f"{team2_name} leads {h2h_t2}-{h2h_t1} in {h2h_total} meetings — they have the psychological edge."
    else:
        h2h_text = f"It's {h2h_t1}-{h2h_t2} in {h2h_total} meetings — nothing to separate them!"

    st.markdown(
        compare_bar("Head-to-Head Record", h2h_t1, h2h_t2,
                     team1_code, team2_code, higher_is_better=True, fmt=".0f"),
        unsafe_allow_html=True,
    )
    st.caption(f"*{h2h_text}*")

    st.markdown("</div>", unsafe_allow_html=True)

    # ----- Section 2: Venue & Toss -----
    st.markdown("""
    <div style="background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 20px; margin: 10px 0;">
        <div style="font-size: 1.1rem; font-weight: 700; color: #e6edf3; margin-bottom: 4px;">
            Venue & Toss Factors
        </div>
        <div style="font-size: 0.8rem; color: #8b949e; margin-bottom: 14px;">
            Does the ground or toss give either team an advantage?
        </div>
    """, unsafe_allow_html=True)

    # Home advantage
    home_team_name = team1_name if result["t1_home"] else (team2_name if result["t2_home"] else None)
    if home_team_name:
        home_text = f"{home_team_name} is playing at HOME — crowd support, familiar conditions, and comfort factor."
        home_icon = "🏠"
    else:
        home_text = "Neutral venue — no home advantage for either team."
        home_icon = "🏟"

    st.markdown(f"""
    <div style="display: flex; align-items: center; gap: 12px; margin: 10px 0; padding: 12px 16px;
                background: #0d1117; border-radius: 8px; border: 1px solid #30363d;">
        <span style="font-size: 1.8rem;">{home_icon}</span>
        <div>
            <div style="font-size: 0.9rem; font-weight: 600; color: #e6edf3;">Home Ground</div>
            <div style="font-size: 0.8rem; color: #b1bac4;">{home_text}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Venue win rates
    st.markdown(
        compare_bar("Win Rate at This Venue", result['t1_venue_wr'] * 100, result['t2_venue_wr'] * 100,
                     team1_code, team2_code, higher_is_better=True, fmt=".0f"),
        unsafe_allow_html=True,
    )
    st.caption(f"*How often each team wins when playing at {venue}.*")

    # Bat first advantage
    bfp = result['bat_first_pct']
    toss_chose = toss_decision
    if bfp > 0.55:
        bat_text = f"Batting first wins {bfp:.0%} of matches here — this ground favours setting a target."
    elif bfp < 0.45:
        bat_text = f"Chasing teams win {1-bfp:.0%} of matches here — this ground favours bowling first."
    else:
        bat_text = f"It's roughly 50-50 between batting first and chasing here ({bfp:.0%} bat-first wins)."

    toss_who = team1_name if toss_winner == team1_name else team2_name
    toss_text = f"{toss_who} won the toss and chose to **{toss_chose}**."

    st.markdown(f"""
    <div style="display: flex; align-items: center; gap: 12px; margin: 10px 0; padding: 12px 16px;
                background: #0d1117; border-radius: 8px; border: 1px solid #30363d;">
        <span style="font-size: 1.8rem;">🪙</span>
        <div>
            <div style="font-size: 0.9rem; font-weight: 600; color: #e6edf3;">Toss & Pitch</div>
            <div style="font-size: 0.8rem; color: #b1bac4;">{toss_text} {bat_text}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # ----- Section 3: Squad Strength -----
    st.markdown("""
    <div style="background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 20px; margin: 10px 0;">
        <div style="font-size: 1.1rem; font-weight: 700; color: #e6edf3; margin-bottom: 4px;">
            Squad Power Comparison
        </div>
        <div style="font-size: 0.8rem; color: #8b949e; margin-bottom: 14px;">
            How do the selected squads compare? Based on the XI, adjusted for the projected impact substitute in the innings where that rule is most likely to matter.
        </div>
    """, unsafe_allow_html=True)

    # Batting
    bat_edge = team1_code if result['t1_bat_sr'] >= result['t2_bat_sr'] else team2_code
    bat_diff = abs(result['t1_bat_sr'] - result['t2_bat_sr'])
    if bat_diff < 3:
        bat_text = "Both batting lineups are equally strong — expect a balanced contest."
    elif bat_edge == team1_code:
        bat_text = f"{team1_name}'s batters score faster on average — they can accelerate better in the death overs."
    else:
        bat_text = f"{team2_name}'s batters score faster on average — they can accelerate better in the death overs."

    st.markdown(
        compare_bar("Batting Power (Strike Rate)", result['t1_bat_sr'], result['t2_bat_sr'],
                     team1_code, team2_code, higher_is_better=True, fmt=".1f"),
        unsafe_allow_html=True,
    )
    st.caption(f"*{bat_text} (Higher strike rate = more runs per ball.)*")

    # Bowling — lower is better
    bowl_edge = team1_code if result['t1_bowl_econ'] <= result['t2_bowl_econ'] else team2_code
    bowl_diff = abs(result['t1_bowl_econ'] - result['t2_bowl_econ'])
    if bowl_diff < 0.3:
        bowl_text = "Both bowling attacks are equally tight — no clear advantage."
    elif bowl_edge == team1_code:
        bowl_text = f"{team1_name}'s bowlers give away fewer runs per over — tighter bowling attack."
    else:
        bowl_text = f"{team2_name}'s bowlers give away fewer runs per over — tighter bowling attack."

    st.markdown(
        compare_bar("Bowling Tightness (Economy)", result['t1_bowl_econ'], result['t2_bowl_econ'],
                     team1_code, team2_code, higher_is_better=False, fmt=".1f"),
        unsafe_allow_html=True,
    )
    st.caption(f"*{bowl_text} (Lower economy = fewer runs conceded per over.)*")

    # Experience
    exp_edge = team1_code if result['t1_exp'] >= result['t2_exp'] else team2_code
    exp_diff = abs(result['t1_exp'] - result['t2_exp'])
    if exp_diff < 10:
        exp_text = "Both squads have similar experience levels."
    elif exp_edge == team1_code:
        exp_text = f"{team1_name} has a much more experienced squad — that matters in pressure situations."
    else:
        exp_text = f"{team2_name} has a much more experienced squad — that matters in pressure situations."

    st.markdown(
        compare_bar("Experience (Avg Matches Played)", result['t1_exp'], result['t2_exp'],
                     team1_code, team2_code, higher_is_better=True, fmt=".0f"),
        unsafe_allow_html=True,
    )
    st.caption(f"*{exp_text} (Average IPL matches played per player in the XI.)*")

    st.markdown("</div>", unsafe_allow_html=True)

# ============================================================
# Footer
# ============================================================
st.markdown("---")
st.caption("Built with XGBoost | Data: IPL 2008-2025 (1,169 matches) | Player names must match cricsheet format")
