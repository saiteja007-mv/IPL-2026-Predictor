"""Check every IPL 2027 squad player resolves, through the app's own resolver, to the right stats.

Uses ipl_core (the same code the app and API run), then for each squad name reports where its stats
come from: ipl / lifetime / supplemental / DEFAULT, and flags names whose resolved cricsheet name
differs from the verified one in Datasets/ipl_2027_name_map.csv.

Run: python check_squads_2027.py      (exit code 1 if any player is wrong or falls to defaults)
"""
import json
import sys
from pathlib import Path

import pandas as pd

from ipl_core.constants import SUPPLEMENTAL_PROFILES_PATH
from ipl_core.names import build_name_resolver, load_player_stats, resolve_player_name

ROOT = Path(__file__).parent

ipl_stats, lifetime_stats = load_player_stats(ROOT)
full_to_cricsheet, _ = build_name_resolver(ROOT)
all_names = sorted(set(ipl_stats) | set(lifetime_stats))
verified = pd.read_csv(ROOT / "Datasets" / "ipl_2027_name_map.csv").fillna("")
verified = dict(zip(verified["full_name"], verified["cricsheet_name"]))
supp = pd.read_csv(ROOT / SUPPLEMENTAL_PROFILES_PATH)
supp_names = set(supp["player_name"]) | set(supp["player_full_name"].dropna())

bad = []
squads = json.loads((ROOT / "Datasets" / "ipl_2027_squads.json").read_text(encoding="utf-8"))["teams"]
for code, t in squads.items():
    for full in t["squad"]:
        resolved, ok = resolve_player_name(full, full_to_cricsheet, all_names)
        src_name = ("ipl" if resolved in ipl_stats else "supplemental" if resolved in supp_names
                    else "lifetime" if resolved in lifetime_stats else "DEFAULT")
        want = verified.get(full, "")
        problem = (src_name == "DEFAULT") or (want and resolved != want) or (not want and src_name != "supplemental")
        if problem:
            bad.append(f"{code:4} {full:24} -> {resolved:22} [{src_name}] verified={want or '-'}")
print(f"{sum(len(t['squad']) for t in squads.values())} squad players checked, {len(bad)} problems")
print("\n".join(bad))
sys.exit(1 if bad else 0)
