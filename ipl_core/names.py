"""Player stats loading and name resolution (moved verbatim from streamlit_app.py; only paths take a root)."""
import os
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import DEFAULT_STATS, SUPPLEMENTAL_PROFILES_PATH
from .paths import DATA_ROOT

# Keys of the app's ROLE_ICONS (UI-only, stays in streamlit_app.py); used for the role_hint check.
_ROLES = ("batter", "bowler", "all_rounder")


def iter_player_name_variants(short_name=None, full_name=None):
    """Generate common lookup variants for a player name."""
    variants = set()

    for raw_name in (short_name, full_name):
        if pd.notna(raw_name) and str(raw_name).strip():
            variants.add(str(raw_name).strip())

    if pd.notna(full_name) and str(full_name).strip():
        parts = str(full_name).strip().split()
        if len(parts) >= 2:
            variants.add(f"{parts[0]} {parts[-1]}")
        if len(parts) >= 3:
            for mid in parts[1:-1]:
                variants.add(f"{parts[0]} {mid}")
                variants.add(f"{mid} {parts[-1]}")
            for start in range(1, len(parts) - 1):
                variants.add(" ".join(parts[start:]))
        if len(parts) >= 4:
            for i in range(len(parts) - 1):
                variants.add(f"{parts[i]} {parts[i+1]}")

    return sorted(v.strip() for v in variants if v and v.strip())


def load_player_stats(root: Path = DATA_ROOT):
    """Load player stats for lookup."""
    supplemental_path = Path(root) / SUPPLEMENTAL_PROFILES_PATH
    player_ipl = pd.read_csv(Path(root) / "Datasets/player_ipl_stats.csv")
    player_lifetime = pd.read_csv(Path(root) / "Datasets/player_lifetime_stats.csv")
    supplemental_profiles = (
        pd.read_csv(supplemental_path) if os.path.exists(supplemental_path) else pd.DataFrame()
    )

    def build_stats_payload(
        batting_sr,
        bowling_econ,
        experience,
        avg_runs,
        batting_innings,
        bowling_innings,
        balls_bowled,
        wickets,
        use_defaults=False,
    ):
        if use_defaults:
            return {
                "batting_sr": DEFAULT_STATS["batting_sr"],
                "bowling_econ": DEFAULT_STATS["bowling_econ"],
                "experience": experience,
                "avg_runs": DEFAULT_STATS["avg_runs"],
                "batting_innings": batting_innings,
                "bowling_innings": bowling_innings,
                "balls_bowled": balls_bowled,
                "wickets": wickets,
            }

        return {
            "batting_sr": batting_sr if pd.notna(batting_sr) else 0,
            "bowling_econ": bowling_econ if pd.notna(bowling_econ) else 0,
            "experience": experience if pd.notna(experience) else 0,
            "avg_runs": avg_runs if pd.notna(avg_runs) else 0,
            "batting_innings": batting_innings if pd.notna(batting_innings) else 0,
            "bowling_innings": bowling_innings if pd.notna(bowling_innings) else 0,
            "balls_bowled": balls_bowled if pd.notna(balls_bowled) else 0,
            "wickets": wickets if pd.notna(wickets) else 0,
        }

    def attach_stats(store, short_name, full_name, stats):
        for alias in iter_player_name_variants(short_name, full_name):
            store[alias] = stats

    ipl_stats = {}
    for _, row in player_ipl.iterrows():
        ipl_stats[row["player"]] = build_stats_payload(
            row["batting_sr"],
            row["bowling_econ"],
            row["ipl_experience"],
            row["avg_runs"],
            row["matches_batted"],
            row["matches_bowled"],
            row["balls_bowled"],
            row["wickets"],
        )

    lifetime = {}
    for _, row in player_lifetime.iterrows():
        experience = row["overall_matches"] if pd.notna(row["overall_matches"]) else 0
        batting_innings = row["overall_batting_innings"] if pd.notna(row["overall_batting_innings"]) else 0
        bowling_innings = row["overall_bowling_innings"] if pd.notna(row["overall_bowling_innings"]) else 0
        balls_bowled = row["overall_balls_bowled"] if pd.notna(row["overall_balls_bowled"]) else 0
        wickets = row["overall_wickets"] if pd.notna(row["overall_wickets"]) else 0
        avg_runs = row["overall_batting_avg"] if pd.notna(row["overall_batting_avg"]) else 0

        has_real_sample = any(v > 0 for v in [experience, batting_innings, bowling_innings, balls_bowled, wickets, avg_runs])
        stats = build_stats_payload(
            row["overall_batting_sr"],
            row["overall_bowling_econ"],
            experience,
            avg_runs,
            batting_innings,
            bowling_innings,
            balls_bowled,
            wickets,
            use_defaults=not has_real_sample,
        )
        attach_stats(lifetime, row["player_name"], row.get("player_full_name"), stats)

    for _, row in supplemental_profiles.iterrows():
        experience = row["experience"] if "experience" in row and pd.notna(row["experience"]) else 0
        batting_innings = row["batting_innings"] if "batting_innings" in row and pd.notna(row["batting_innings"]) else 0
        bowling_innings = row["bowling_innings"] if "bowling_innings" in row and pd.notna(row["bowling_innings"]) else 0
        balls_bowled = row["balls_bowled"] if "balls_bowled" in row and pd.notna(row["balls_bowled"]) else 0
        wickets = row["wickets"] if "wickets" in row and pd.notna(row["wickets"]) else 0
        avg_runs = row["avg_runs"] if "avg_runs" in row and pd.notna(row["avg_runs"]) else 0
        placeholder = bool(row["is_placeholder"]) if "is_placeholder" in row and pd.notna(row["is_placeholder"]) else False

        stats = build_stats_payload(
            row["batting_sr"] if "batting_sr" in row else np.nan,
            row["bowling_econ"] if "bowling_econ" in row else np.nan,
            experience,
            avg_runs,
            batting_innings,
            bowling_innings,
            balls_bowled,
            wickets,
            use_defaults=placeholder,
        )
        attach_stats(lifetime, row["player_name"], row.get("player_full_name"), stats)

    return ipl_stats, lifetime


def build_name_resolver(root: Path = DATA_ROOT):
    """
    Build mappings to resolve full player names (e.g. "Virat Kohli")
    to cricsheet format (e.g. "V Kohli").

    Strategy (in order):
    1. Exact match in ipl_stats / lifetime_stats — already works, skip
    2. Full name lookup from players-data-updated.csv
    3. Fuzzy match against all known names
    """
    supplemental_path = Path(root) / SUPPLEMENTAL_PROFILES_PATH
    meta = pd.read_csv(Path(root) / "Datasets/players-data-updated.csv")
    player_lifetime = pd.read_csv(Path(root) / "Datasets/player_lifetime_stats.csv")
    supplemental_profiles = (
        pd.read_csv(supplemental_path) if os.path.exists(supplemental_path) else pd.DataFrame()
    )

    # Map: lowercase full name -> cricsheet name
    # e.g. "virat kohli" -> "V Kohli"
    full_to_cricsheet = {}
    for _, row in meta.iterrows():
        cricsheet = row["player_name"]
        full_name = row["player_full_name"]
        if pd.notna(full_name) and pd.notna(cricsheet):
            for alias in iter_player_name_variants(cricsheet, full_name):
                full_to_cricsheet[alias.lower()] = cricsheet

    # Add mappings from lifetime stats for players absent from players-data-updated.csv
    for _, row in player_lifetime.iterrows():
        cricsheet = row["player_name"]
        full_name = row.get("player_full_name")
        if pd.notna(cricsheet):
            for alias in iter_player_name_variants(cricsheet, full_name):
                full_to_cricsheet.setdefault(alias.lower(), cricsheet)

    # Add supplemental mappings for 2026 players missing historical records
    for _, row in supplemental_profiles.iterrows():
        cricsheet = row["player_name"]
        full_name = row.get("player_full_name")
        if pd.notna(cricsheet):
            for alias in iter_player_name_variants(cricsheet, full_name):
                full_to_cricsheet.setdefault(alias.lower(), cricsheet)

    # IPL 2027 squad map (person-id verified by build_player_stats.py) wins over the looser maps above
    if os.path.exists(Path(root) / "Datasets/ipl_2027_name_map.csv"):
        name_map = pd.read_csv(Path(root) / "Datasets/ipl_2027_name_map.csv").dropna(subset=["cricsheet_name"])
        for _, row in name_map.iterrows():
            full_to_cricsheet[row["full_name"].strip().lower()] = row["cricsheet_name"].strip()

    # Load IPL 2026 specific name mappings (covers new/uncapped players)
    name_map_path = Path(root) / "Datasets/ipl_2026_name_map.csv"
    if os.path.exists(name_map_path):
        name_map = pd.read_csv(name_map_path)
        for _, row in name_map.iterrows():
            key = row["full_name"].strip().lower()
            if key not in full_to_cricsheet:
                full_to_cricsheet[key] = row["cricsheet_name"].strip()

    return full_to_cricsheet, meta


def build_player_meta_lookup(players_meta, root: Path = DATA_ROOT):
    """Create a lowercase name -> batting/bowling style lookup."""
    supplemental_path = Path(root) / SUPPLEMENTAL_PROFILES_PATH
    player_lifetime = pd.read_csv(Path(root) / "Datasets/player_lifetime_stats.csv")
    supplemental_profiles = (
        pd.read_csv(supplemental_path) if os.path.exists(supplemental_path) else pd.DataFrame()
    )

    lookup = {}
    meta_sources = [players_meta, player_lifetime, supplemental_profiles]

    for source in meta_sources:
        for _, row in source.iterrows():
            bat_style = row["bat_style"] if "bat_style" in row and pd.notna(row["bat_style"]) else ""
            bowl_style = row["bowl_style"] if "bowl_style" in row and pd.notna(row["bowl_style"]) else ""
            role_hint = row["role_hint"] if "role_hint" in row and pd.notna(row["role_hint"]) else ""

            for alias in iter_player_name_variants(row.get("player_name"), row.get("player_full_name")):
                lookup[alias.lower()] = {
                    "bat_style": bat_style,
                    "bowl_style": bowl_style,
                    "role_hint": role_hint,
                }

    return lookup


def resolve_player_name(name, full_to_cricsheet, all_cricsheet_names):
    """
    Resolve a user-typed name to the cricsheet format name.
    Returns (cricsheet_name, was_resolved).

    Examples:
      "Virat Kohli"    -> ("V Kohli", True)
      "V Kohli"        -> ("V Kohli", True)       # already correct
      "Rohit Sharma"   -> ("RG Sharma", True)
      "Unknown Dude"   -> ("Unknown Dude", False)  # can't resolve
    """
    # 1. Full name -> cricsheet name first. Lifetime stats are also keyed by full-name aliases
    #    ("Virat Kohli"), so checking known names first returned the alias and skipped the
    #    IPL stats the model was trained on ("V Kohli").
    key = name.strip().lower()
    if key in full_to_cricsheet:
        return full_to_cricsheet[key], True

    # 2. Already a known cricsheet name?
    if name in all_cricsheet_names:
        return name, True

    # 3. Last-name match — find all names sharing the same last name
    #    then pick the best by first-name similarity
    last_name = name.strip().split()[-1].lower()
    first_name = name.strip().split()[0].lower() if len(name.strip().split()) > 1 else ""
    last_name_matches = [n for n in all_cricsheet_names if n.lower().split()[-1] == last_name]

    if last_name_matches:
        if len(last_name_matches) == 1:
            return last_name_matches[0], True
        # Multiple matches — pick by best overall similarity
        best_score, best_match = 0, last_name_matches[0]
        for candidate in last_name_matches:
            score = SequenceMatcher(None, key, candidate.lower()).ratio()
            # Boost if first initial matches
            if first_name and candidate[0].lower() == first_name[0]:
                score += 0.15
            if score > best_score:
                best_score, best_match = score, candidate
        return best_match, True

    # 4. General fuzzy match (fallback)
    best_score = 0
    best_match = None
    for known in all_cricsheet_names:
        score = SequenceMatcher(None, key, known.lower()).ratio()
        if score > best_score:
            best_score = score
            best_match = known

    if best_score >= 0.65:
        return best_match, True

    return name, False


def get_player_stats(name, ipl_stats, lifetime_stats):
    if name in ipl_stats:
        return ipl_stats[name]
    if name in lifetime_stats:
        return lifetime_stats[name]
    return DEFAULT_STATS.copy()


def infer_player_role(name, full_to_cricsheet, all_cricsheet_names, player_meta_lookup, ipl_stats, lifetime_stats):
    """Infer whether a player is primarily a batter, bowler, or all-rounder."""
    resolved_name, _ = resolve_player_name(name, full_to_cricsheet, all_cricsheet_names)
    stats = get_player_stats(resolved_name, ipl_stats, lifetime_stats)

    meta = player_meta_lookup.get(name.strip().lower()) or player_meta_lookup.get(resolved_name.strip().lower(), {})
    bowl_style = str(meta.get("bowl_style", "") or "").strip().lower()
    role_hint = str(meta.get("role_hint", "") or "").strip().lower()

    if role_hint in _ROLES:
        return role_hint

    batting_innings = float(stats.get("batting_innings", 0) or 0)
    avg_runs = float(stats.get("avg_runs", 0) or 0)
    bowling_innings = float(stats.get("bowling_innings", 0) or 0)
    balls_bowled = float(stats.get("balls_bowled", 0) or 0)
    wickets = float(stats.get("wickets", 0) or 0)

    has_real_batting = batting_innings >= 15 and avg_runs >= 16
    has_real_bowling = wickets >= 12 or balls_bowled >= 360 or (bowling_innings >= 25 and wickets >= 8)

    if has_real_bowling and has_real_batting:
        return "all_rounder"
    if has_real_bowling:
        return "bowler"

    has_declared_bowling_style = bowl_style not in {"", "null", "none", "-", "na", "n/a"}
    if has_declared_bowling_style and (bowling_innings >= 8 or balls_bowled >= 96):
        return "all_rounder" if has_real_batting else "bowler"

    return "batter"
