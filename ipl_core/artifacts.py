"""Model artifacts and the one-shot Bundle every consumer (Streamlit, FastAPI, tests) loads from."""
import hashlib
import json
import pickle
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from .constants import SUPPLEMENTAL_PROFILES_PATH
from .features import normalize_team
from .names import build_name_resolver, build_player_meta_lookup, load_player_stats
from .paths import DATA_ROOT


def model_file_hash(root: Path = DATA_ROOT) -> str:
    """Return a hash of model file modification times to invalidate cache on new artifacts."""
    h = hashlib.md5()
    for fname in ["xgb_model.pkl", "elo_ratings.pkl", "feature_columns.pkl", "alias_map.pkl", "match_history.pkl"]:
        p = Path(root) / "Models" / fname
        if p.exists():
            h.update(str(p.stat().st_mtime_ns).encode())
    return h.hexdigest()


# Every Datasets/ file the API reads (load_bundle, names, points_table). A change to any of them
# must reach the running API through the store's hash reload.
BUNDLE_DATA_FILES = (
    "Datasets/ipl_2027_squads.json", "Datasets/player_ipl_stats.csv", "Datasets/player_lifetime_stats.csv",
    "Datasets/players-data-updated.csv", "Datasets/ipl_2026_name_map.csv", "Datasets/ipl_2027_name_map.csv",
    "Datasets/matches.csv", "Datasets/ipl_2026_scores.json", SUPPLEMENTAL_PROFILES_PATH,
)


def bundle_file_hash(root: Path = DATA_ROOT) -> str:
    """Hash of the model files plus every data file the Bundle is built from (mtime and size)."""
    h = hashlib.md5(model_file_hash(root).encode())
    for rel in BUNDLE_DATA_FILES:
        p = Path(root) / rel
        if p.exists():
            st = p.stat()
            h.update(f"{rel}:{st.st_mtime_ns}:{st.st_size}".encode())
    return h.hexdigest()


def load_model(root: Path = DATA_ROOT):
    """Load all saved model artifacts."""
    models_dir = Path(root) / "Models"
    with open(models_dir / "xgb_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(models_dir / "feature_columns.pkl", "rb") as f:
        feature_cols = pickle.load(f)
    with open(models_dir / "elo_ratings.pkl", "rb") as f:
        elo_ratings = pickle.load(f)
    with open(models_dir / "alias_map.pkl", "rb") as f:
        alias_map = pickle.load(f)
    with open(models_dir / "match_history.pkl", "rb") as f:
        match_history = pickle.load(f)
    return model, feature_cols, elo_ratings, alias_map, match_history


@dataclass(frozen=True, eq=False)
class Bundle:
    model: object
    feature_cols: list
    elo_ratings: dict
    alias_map: dict
    match_history: list
    ipl_stats: dict
    lifetime_stats: dict
    full_to_cricsheet: dict
    players_meta: pd.DataFrame
    player_meta_lookup: dict
    all_cricsheet_names: list
    squads: dict  # team code -> {"squad": [...], "overseas": [...], ...} from ipl_2027_squads.json
    supplemental_names: set
    results: list  # (date, frozenset({team_a, team_b}), winner_code) from matches.csv
    latest_match_date: date
    hash: str


def load_bundle(root: Path = DATA_ROOT) -> Bundle:
    root = Path(root)
    model, feature_cols, elo_ratings, alias_map, match_history = load_model(root)
    ipl_stats, lifetime_stats = load_player_stats(root)
    full_to_cricsheet, players_meta = build_name_resolver(root)
    player_meta_lookup = build_player_meta_lookup(players_meta, root)

    # All known cricsheet-format names (for fuzzy matching)
    all_cricsheet_names = sorted(set(list(ipl_stats.keys()) + list(lifetime_stats.keys())))

    squads_path = root / "Datasets/ipl_2027_squads.json"
    squads = {}
    if squads_path.exists():
        squads = json.loads(squads_path.read_text(encoding="utf-8"))["teams"]

    supp_path = root / SUPPLEMENTAL_PROFILES_PATH
    supplemental_names = set()
    if supp_path.exists():
        supp = pd.read_csv(supp_path)
        supplemental_names = set(supp["player_name"]) | set(supp["player_full_name"].dropna())

    matches = pd.read_csv(root / "Datasets/matches.csv")
    dates = pd.to_datetime(matches["date"]).dt.date
    results = []
    for d, t1, t2, w in zip(dates, matches["team1"], matches["team2"], matches["winner"]):
        if pd.isna(w):
            continue
        results.append((d, frozenset({normalize_team(t1, alias_map), normalize_team(t2, alias_map)}),
                        normalize_team(w, alias_map)))

    return Bundle(
        model=model, feature_cols=feature_cols, elo_ratings=elo_ratings, alias_map=alias_map,
        match_history=match_history, ipl_stats=ipl_stats, lifetime_stats=lifetime_stats,
        full_to_cricsheet=full_to_cricsheet, players_meta=players_meta,
        player_meta_lookup=player_meta_lookup, all_cricsheet_names=all_cricsheet_names,
        squads=squads, supplemental_names=supplemental_names, results=results,
        latest_match_date=max(dates), hash=bundle_file_hash(root),
    )
