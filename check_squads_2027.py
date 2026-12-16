"""Check every IPL 2027 squad player resolves, through the app's own resolver, to the right stats.

Runs the app module up to its auth gate (no UI), then for each squad name reports where its stats
come from: ipl / lifetime / supplemental / DEFAULT, and flags names whose resolved cricsheet name
differs from the verified one in Datasets/ipl_2027_name_map.csv.

Run: python check_squads_2027.py      (exit code 1 if any player is wrong or falls to defaults)
"""
import json
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
logging.disable(logging.WARNING)  # streamlit "no runtime" warnings

src = (ROOT / "streamlit_app.py").read_text(encoding="utf-8")
ns = {"__name__": "check"}
exec(compile(src[: src.index("# Auth Gate")], "streamlit_app.py", "exec"), ns)  # definitions only, no UI

ipl_stats, lifetime_stats = ns["load_player_stats"]()
full_to_cricsheet, _ = ns["build_name_resolver"]()
all_names = sorted(set(ipl_stats) | set(lifetime_stats))
verified = pd.read_csv(ROOT / "Datasets" / "ipl_2027_name_map.csv").fillna("")
verified = dict(zip(verified["full_name"], verified["cricsheet_name"]))
supp = pd.read_csv(ROOT / ns["SUPPLEMENTAL_PROFILES_PATH"])
supp_names = set(supp["player_name"]) | set(supp["player_full_name"].dropna())

bad = []
squads = json.loads((ROOT / "Datasets" / "ipl_2027_squads.json").read_text(encoding="utf-8"))["teams"]
for code, t in squads.items():
    for full in t["squad"]:
        resolved, ok = ns["resolve_player_name"](full, full_to_cricsheet, all_names)
        src_name = ("ipl" if resolved in ipl_stats else "supplemental" if resolved in supp_names
                    else "lifetime" if resolved in lifetime_stats else "DEFAULT")
        want = verified.get(full, "")
        problem = (src_name == "DEFAULT") or (want and resolved != want) or (not want and src_name != "supplemental")
        if problem:
            bad.append(f"{code:4} {full:24} -> {resolved:22} [{src_name}] verified={want or '-'}")
print(f"{sum(len(t['squad']) for t in squads.values())} squad players checked, {len(bad)} problems")
print("\n".join(bad))
sys.exit(1 if bad else 0)
