"""Rebuild player stats from a cricsheet JSON zip (default: Datasets/cricsheet_cache/all_male_json.zip).

Writes (column contracts unchanged, the app and retrain_model.py read them):
  Datasets/player_ipl_stats.csv       one row per IPL player (all IPL seasons in the zip)
  Datasets/player_lifetime_stats.csv  per-scope career stats, all formats
Plus, for the IPL 2027 squads (Datasets/ipl_2027_squads.json):
  Datasets/ipl_2027_name_map.csv      squad name -> cricsheet name/id, and how it was matched
  Datasets/ipl_2027_squad_stats.csv   one row per squad player: IPL + all-T20 + Indian-domestic stats

Lifetime scopes: overall = every match in the zip (all formats); international = team_type international;
ipl/psl/hundred/bbl/t10 by event name; national = Indian domestic (SMAT, Vijay Hazare, Ranji...);
other = overseas franchise leagues (CPL, SA20, ILT20, MLC, BPL, LPL...); domestic = remaining club cricket.

Usage: python build_player_stats.py [zip_path]
"""
import json
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
DATA = ROOT / "Datasets"
ZIP = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA / "cricsheet_cache" / "all_male_json.zip"

SCOPES = ["overall", "international", "national", "domestic", "ipl", "psl", "hundred", "bbl", "t10", "other"]
STAT_COLS = ["matches", "batting_innings", "runs", "balls_faced", "dismissals", "fours", "sixes",
             "bowling_innings", "balls_bowled", "runs_conceded", "wickets", "catches", "stumpings", "run_outs"]
(M, BI, R, BF, DIS, F4, S6, WI, BB, RC, W, CT, ST, RO) = range(14)
BOWLER_KINDS = {"bowled", "caught", "lbw", "stumped", "caught and bowled", "hit wicket"}
NOT_OUT_KINDS = {"retired hurt", "retired not out"}
INDIAN_DOMESTIC = re.compile(r"Mushtaq Ali|Vijay Hazare|Ranji|Deodhar|Duleep|Irani", re.I)
FRANCHISE = re.compile(r"Caribbean Premier|SA20|International League T20|Major League Cricket|"
                       r"Bangladesh Premier|Lanka Premier|Global T20|Nepal Premier", re.I)


def scopes_for(info):
    event = (info.get("event") or {}).get("name", "")
    if info.get("team_type") == "international":
        main = "international"
    elif event == "Indian Premier League":
        main = "ipl"
    elif "Pakistan Super League" in event:
        main = "psl"
    elif event.startswith("The Hundred"):
        main = "hundred"
    elif "Big Bash League" in event:
        main = "bbl"
    elif "T10" in event:
        main = "t10"
    elif INDIAN_DOMESTIC.search(event):
        main = "national"
    elif FRANCHISE.search(event):
        main = "other"
    else:
        main = "domestic"
    out = ["overall", main]
    if info.get("match_type") in ("T20", "IT20"):
        out.append("t20")  # extra scope, only used for the squad view
    return out


def scan(zip_path):
    stats = defaultdict(lambda: [0] * 14)        # (person_id, scope) -> counters
    names, last_date, last_ctx = {}, {}, {}       # person_id -> latest name / last match date / "team @ event"
    with zipfile.ZipFile(zip_path) as z:
        files = [n for n in z.namelist() if n.endswith(".json")]
        for i, fn in enumerate(files):
            d = json.loads(z.read(fn))
            info = d["info"]
            if info.get("gender", "male") != "male":
                continue
            reg = info.get("registry", {}).get("people", {})
            date = info["dates"][0]
            scopes = scopes_for(info)
            event = (info.get("event") or {}).get("name", info.get("match_type", ""))
            for team, team_players in info.get("players", {}).items():
                for n in team_players:
                    pid = reg.get(n, n)
                    if date >= last_date.get(pid, ""):
                        names[pid], last_date[pid], last_ctx[pid] = n, date, f"{team} @ {event}"
                    for s in scopes:
                        stats[pid, s][M] += 1
            for inn_no, inn in enumerate(d.get("innings", [])):
                batted, bowled = set(), set()
                for over in inn.get("overs", []):
                    for dl in over["deliveries"]:
                        bat, bowl = reg.get(dl["batter"], dl["batter"]), reg.get(dl["bowler"], dl["bowler"])
                        ns = reg.get(dl["non_striker"], dl["non_striker"])
                        ex = dl.get("extras", {})
                        rb = dl["runs"]["batter"]
                        wide, nb = ex.get("wides", 0), ex.get("noballs", 0)
                        batted.update((bat, ns))
                        bowled.add(bowl)
                        for s in scopes:
                            b, w = stats[bat, s], stats[bowl, s]
                            b[R] += rb
                            if not wide:
                                b[BF] += 1
                            if not dl["runs"].get("non_boundary"):
                                if rb == 4:
                                    b[F4] += 1
                                elif rb == 6:
                                    b[S6] += 1
                            if not wide and not nb:
                                w[BB] += 1
                            w[RC] += rb + wide + nb
                        for wk in dl.get("wickets", []):
                            kind = wk["kind"]
                            out = reg.get(wk["player_out"], wk["player_out"])
                            fielders = [reg.get(f.get("name"), f.get("name")) for f in wk.get("fielders", []) if f.get("name")]
                            for s in scopes:
                                if kind not in NOT_OUT_KINDS:
                                    stats[out, s][DIS] += 1
                                if kind in BOWLER_KINDS:
                                    stats[bowl, s][W] += 1
                                if kind == "caught" and fielders:
                                    stats[fielders[0], s][CT] += 1
                                elif kind == "caught and bowled":
                                    stats[bowl, s][CT] += 1
                                elif kind == "stumped" and fielders:
                                    stats[fielders[0], s][ST] += 1
                                elif kind == "run out":
                                    for f in fielders:
                                        stats[f, s][RO] += 1
                for s in scopes:
                    for p in batted:
                        stats[p, s][BI] += 1
                    for p in bowled:
                        stats[p, s][WI] += 1
            if i % 2000 == 0:
                print(f"  scanned {i}/{len(files)}", flush=True)
    return stats, names, last_date, last_ctx


def div(a, b):
    return round(a / b, 4) if b else 0


def scope_block(c, s):
    return {f"{s}_{k}": c[i] for i, k in enumerate(STAT_COLS)} | {
        f"{s}_batting_avg": div(c[R], c[DIS]), f"{s}_batting_sr": div(100 * c[R], c[BF]),
        f"{s}_bowling_avg": div(c[RC], c[W]), f"{s}_bowling_econ": div(6 * c[RC], c[BB]),
        f"{s}_bowling_sr": div(c[BB], c[W])}


def ipl_row(name, c):
    return {"player": name, "matches_batted": c[BI], "total_runs": c[R], "balls_faced": c[BF],
            "fours": c[F4], "sixes": c[S6], "batting_sr": div(100 * c[R], c[BF]), "avg_runs": div(c[R], c[BI]),
            "boundary_pct": div(4 * c[F4] + 6 * c[S6], c[R]), "matches_bowled": c[WI], "balls_bowled": c[BB],
            "runs_conceded": c[RC], "wickets": c[W], "overs": round(c[BB] / 6, 4),
            "bowling_econ": div(6 * c[RC], c[BB]), "bowling_sr": div(c[BB], c[W]),
            "ipl_experience": max(c[BI], c[WI])}  # same definition as the previous file


def resolve_squads(names, last_date, last_ctx, stats):
    """Map each 2027 squad name to a cricsheet person id."""
    by_name = defaultdict(list)
    for pid, n in names.items():
        by_name[n.lower()].append(pid)
    known = {}  # full name (lower) -> cricsheet name, from the curated files this project already has
    for path, full, short in [("player_lifetime_stats.csv", "player_full_name", "player_name"),
                              ("players-data-updated.csv", "player_full_name", "player_name"),
                              ("player_2026_supplemental_profiles.csv", "player_full_name", "player_name"),
                              ("ipl_2026_name_map.csv", "full_name", "cricsheet_name")]:
        df = pd.read_csv(DATA / path)
        if "player_id" in df:  # rows this script generated carry cricsheet hex ids: not curated, skip
            df = df[pd.to_numeric(df["player_id"], errors="coerce").notna()]
        for f, s in zip(df[full], df[short]):
            if isinstance(f, str) and isinstance(s, str):
                known.setdefault(f.strip().lower(), s.strip())
    override_path = DATA / "ipl_2027_name_overrides.csv"  # manual fixes: full_name,cricsheet_id
    overrides = {}
    if override_path.exists():
        o = pd.read_csv(override_path, dtype=str).fillna("")
        overrides = dict(zip(o["full_name"].str.lower(), o["cricsheet_id"]))

    def best(pids):  # same-named people: prefer IPL history, then the most recently active
        return max(pids, key=lambda p: (stats.get((p, "ipl"), [0])[M] > 0, last_date.get(p, "")))

    def plausible(pid, overseas):
        # ponytail: crude guard against same-name strangers (e.g. a 2016 J&K "Rohit Sharma");
        # anything it cannot settle goes in ipl_2027_name_overrides.csv
        if stats.get((pid, "ipl"), [0])[M]:
            return True
        if last_date.get(pid, "") < "2020":
            return False
        return overseas or bool(re.search(r"Syed Mushtaq|Ranji|Vijay Hazare|India", last_ctx.get(pid, "")))

    squads = json.loads((DATA / "ipl_2027_squads.json").read_text(encoding="utf-8"))["teams"]
    rows = []
    for code, t in squads.items():
        for full in t["squad"]:
            key, pid, method, cands = full.lower(), None, "", ""
            overseas = full in t["overseas"]
            exact = [p for p in by_name.get(key, []) if plausible(p, overseas)]
            if key in overrides:
                pid, method = overrides[key] or None, "manual" if overrides[key] else "manual:none"
            elif key in known and known[key].lower() in by_name:
                pid, method = best(by_name[known[key].lower()]), "known_map"
            elif exact:
                pid, method = best(exact), "exact"
            else:  # surname + first initial, plausible people only
                toks = full.replace(".", " ").split()
                sur, first = toks[-1].lower(), toks[0][0].lower()
                fname = toks[0].lower()

                def fits(cs):  # cs = cricsheet name as written, e.g. "RK Singh" or "Rinku Singh"
                    parts = cs.split()
                    if len(parts) < 2 or parts[-1].lower() != sur:
                        return False
                    return parts[0][0].lower() == first if parts[0].isupper() else parts[0].lower() == fname

                found = [p for p, n in names.items() if fits(n) and plausible(p, overseas)]
                if len(found) == 1:
                    pid, method = found[0], "initial+surname"
                elif found:
                    method = "ambiguous"
                    cands = "; ".join(f"{names[p]} ({p}, {last_ctx[p]}, {last_date[p]})" for p in found)
                else:
                    method = "not_found"
            rows.append({"team": code, "full_name": full, "cricsheet_name": names.get(pid, ""),
                         "cricsheet_id": pid or "", "method": method,
                         "last_seen": f"{last_ctx.get(pid, '')} {last_date.get(pid, '')}".strip(), "candidates": cands,
                         "role": t["roles"][full], "overseas": full in t["overseas"],
                         "price_cr": t["auction_buys_cr"].get(full), "new_this_season": full in t["new_this_season"]})
    return pd.DataFrame(rows)


def balls_from_overs(o):  # cricket notation: 3.4 overs = 22 balls
    whole = int(o)
    return whole * 6 + round((o - whole) * 10)


def side_aggregates():
    """Per-player totals from Datasets/ipl_2027_side_league_stats.csv (state leagues etc., sourced by hand).

    Skips NONE FOUND and low-confidence rows. Per competition a 'career...' row wins and season rows only
    fill fields it lacks. Balls faced / runs conceded come from SR / economy when a page gave only those;
    with no overs anywhere, economy is the mean of the stated economies.
    """
    path = DATA / "ipl_2027_side_league_stats.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    df = df[(df["competition"] != "NONE FOUND") & (df["confidence"].str.lower() != "low")].copy()
    cnt = ["matches", "bat_innings", "runs", "balls_faced", "bowl_innings", "balls_bowled", "runs_conceded", "wickets"]
    num = cnt + ["overs", "batting_sr", "economy"]
    df[[c for c in num if c != "balls_bowled"]] = df[[c for c in num if c != "balls_bowled"]].apply(pd.to_numeric, errors="coerce")
    df["balls_faced"] = df["balls_faced"].fillna((100 * df["runs"] / df["batting_sr"]).round())
    df["balls_bowled"] = df["overs"].map(lambda o: balls_from_overs(o) if pd.notna(o) else float("nan"))
    df["runs_conceded"] = df["runs_conceded"].fillna((df["economy"] * df["balls_bowled"] / 6).round())
    # rates only from rows that give both halves: runs without balls would inflate SR/avg/economy
    inn = df["bat_innings"].fillna(df["matches"])  # ponytail: matches stand in for innings when that's all a page gives
    pairs = {"sr_runs": df["runs"].where(df["balls_faced"].notna()), "sr_balls": df["balls_faced"].where(df["runs"].notna()),
             "avg_runs": df["runs"].where(inn.notna()), "avg_inn": inn.where(df["runs"].notna()),
             "ec_rc": df["runs_conceded"].where(df["balls_bowled"].notna()),
             "ec_balls": df["balls_bowled"].where(df["runs_conceded"].notna())}
    df = df.assign(**pairs)
    cnt = cnt + list(pairs)
    comps = []
    for (name, comp), g in df.groupby(["full_name", "competition"]):
        career = g["season"].astype(str).str.startswith("career")
        row = g.loc[~career, cnt].sum(min_count=1)
        row["economy"] = g.loc[~career, "economy"].mean()
        if career.any():
            row = g.loc[career, cnt + ["economy"]].iloc[0].astype(float).combine_first(row)
        row["full_name"] = name
        row["label"] = "; ".join(f"{comp} {y}" for y in g["season"])
        comps.append(row)
    out = {}
    for name, g in pd.DataFrame(comps).groupby("full_name"):
        s = g[cnt].sum()  # NaN-skipping
        i = lambda k: int(s[k])
        out[name] = {"side_matches": i("matches"), "side_bat_innings": i("bat_innings"),
                     "side_runs": i("runs"), "side_balls_faced": i("balls_faced"),
                     "side_batting_sr": div(100 * s["sr_runs"], s["sr_balls"]),
                     "side_avg_runs": div(s["avg_runs"], s["avg_inn"]),
                     "side_bowl_innings": i("bowl_innings"), "side_balls_bowled": i("balls_bowled"),
                     "side_runs_conceded": i("runs_conceded"), "side_wickets": i("wickets"),
                     "side_bowling_econ": div(6 * s["ec_rc"], s["ec_balls"])
                     or (round(g["economy"].mean(), 2) if g["economy"].notna().any() else 0),
                     "side_competitions": "; ".join(g["label"])}
    return out


def main():
    print(f"scanning {ZIP}")
    stats, names, last_date, last_ctx = scan(ZIP)
    pids = {pid for pid, _ in stats}

    # player_ipl_stats.csv: one row per name; if two people share a cricsheet name keep the busier one
    ipl = {}
    for pid in pids:
        c = stats.get((pid, "ipl"))
        if c and c[M] and pid in names:
            n = names[pid]
            if n not in ipl or c[M] > ipl[n][1]:
                ipl[n] = (pid, c[M])
    pd.DataFrame([ipl_row(n, stats[pid, "ipl"]) for n, (pid, _) in sorted(ipl.items())]).to_csv(
        DATA / "player_ipl_stats.csv", index=False)

    nm = resolve_squads(names, last_date, last_ctx, stats)
    nm.drop(columns=["role", "overseas", "price_cr", "new_this_season"]).to_csv(DATA / "ipl_2027_name_map.csv", index=False)

    # player_lifetime_stats.csv: every IPL player + every resolved 2027 squad player
    old = pd.read_csv(DATA / "player_lifetime_stats.csv")
    meta = pd.concat([old[["player_id", "player_name", "player_full_name", "bat_style", "bowl_style", "field_pos"]],
                      pd.read_csv(DATA / "players-data-updated.csv")]).drop_duplicates("player_name").set_index("player_name")
    squad_full = dict(zip(nm["cricsheet_id"], nm["full_name"]))
    keep = {pid for _, (pid, _) in ipl.items()} | {p for p in nm["cricsheet_id"] if p}
    life = []
    for pid in sorted(keep, key=lambda p: names.get(p, p)):
        n = names.get(pid, "")
        m = meta.loc[n] if n in meta.index else None
        row = {"player_id": m["player_id"] if m is not None else pid, "player_name": n,
               "player_full_name": m["player_full_name"] if m is not None else squad_full.get(pid, n),
               "bat_style": m["bat_style"] if m is not None else "", "bowl_style": m["bowl_style"] if m is not None else "",
               "field_pos": m["field_pos"] if m is not None else ""}
        for s in SCOPES:
            row |= scope_block(stats.get((pid, s), [0] * 14), s)
        life.append(row)
    pd.DataFrame(life)[old.columns].to_csv(DATA / "player_lifetime_stats.csv", index=False)

    # ipl_2027_squad_stats.csv: the scouting view (cricsheet scopes + sourced side-league totals)
    side = side_aggregates()
    view = []
    for r in nm.to_dict("records"):
        pid = r["cricsheet_id"]
        row = {k: r[k] for k in ["team", "full_name", "role", "overseas", "price_cr", "new_this_season", "cricsheet_name"]}
        row["last_match"] = last_date.get(pid, "")
        for s in ["ipl", "t20", "national", "international"]:
            row |= scope_block(stats.get((pid, s), [0] * 14), s) if pid else {}
        row |= side.get(r["full_name"], {})
        view.append(row)
    pd.DataFrame(view).to_csv(DATA / "ipl_2027_squad_stats.csv", index=False)

    # player_2027_supplemental_profiles.csv: squad players with no cricsheet record get their own profile
    # (side-league numbers, else a placeholder), so the app never fuzzy-matches them to a stranger
    roles = {"BAT": "batter", "WK": "batter", "AR": "all_rounder", "SPIN": "bowler", "PACE": "bowler"}
    supp = []
    for r in nm[nm["cricsheet_id"] == ""].to_dict("records"):
        a = side.get(r["full_name"], {})
        bi, bb = a.get("side_bat_innings", 0), a.get("side_balls_bowled", 0)
        supp.append({"player_name": r["full_name"], "player_full_name": r["full_name"], "bat_style": "", "bowl_style": "",
                     "batting_sr": a.get("side_batting_sr") or None, "bowling_econ": a.get("side_bowling_econ") or None,
                     "experience": a.get("side_matches", 0), "avg_runs": a.get("side_avg_runs", 0),
                     "batting_innings": bi, "bowling_innings": a.get("side_bowl_innings", 0), "balls_bowled": bb,
                     "wickets": a.get("side_wickets", 0), "role_hint": roles[r["role"]],
                     "is_placeholder": not a.get("side_matches")})
    pd.DataFrame(supp).to_csv(DATA / "player_2027_supplemental_profiles.csv", index=False)

    print(f"player_ipl_stats: {len(ipl)} | lifetime: {len(life)} | squad players: {len(nm)} | "
          f"side-league players: {len(side)} | supplemental: {len(supp)}")
    print(nm["method"].value_counts().to_string())


if __name__ == "__main__":
    main()
