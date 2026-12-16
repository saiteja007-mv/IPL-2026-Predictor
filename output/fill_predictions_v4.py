"""Rolling-retrain walk-forward XGBoost prediction for IPL 2026.

Mirrors the real production workflow: GitHub Actions retrains after every
completed match. So for each 2026 match in order:
  1. Train XGBoost on ALL matches strictly before this one
  2. Predict this match using current Elo / form / venue history / XI strength
  3. Match completes -> append to training set, update Elo + history
  4. Continue to next match

This is the most faithful reconstruction of what your model actually
predicted match-by-match through the season.
"""
import os, json, pickle, zipfile, shutil
import numpy as np, pandas as pd
from collections import defaultdict
from pathlib import Path
from xgboost import XGBClassifier
from openpyxl import load_workbook
import time

BASE_DIR = Path(r"D:/Projects/IPL 2026")
DATA_DIR = BASE_DIR / "Datasets"
MODELS_DIR = BASE_DIR / "Models"
XLSX = BASE_DIR / "output" / "IPL_2026_Predictions.xlsx"

HOME_GROUNDS = {"MI":"Wankhede Stadium","CSK":"MA Chidambaram Stadium","RCB":"M Chinnaswamy Stadium",
    "KKR":"Eden Gardens","DC":"Arun Jaitley Stadium","SRH":"Rajiv Gandhi International Stadium",
    "RR":"Sawai Mansingh Stadium","PK":"Maharaja Yadavindra Singh Stadium",
    "LSG":"BRSABV Ekana Cricket Stadium","GT":"Narendra Modi Stadium"}
SECONDARY_GROUNDS = {"RCB":"Shaheed Veer Narayan Singh International Cricket Stadium",
    "PK":"HPCA Cricket Stadium","RR":"ACA Cricket Stadium"}
DEFAULT_STATS = {"batting_sr":120.0,"bowling_econ":8.0,"experience":0,"avg_runs":20.0}
VENUE_SHORT = {
    'Wankhede Stadium':'Wankhede Stadium','MA Chidambaram Stadium':'MA Chidambaram Stadium',
    'M.Chinnaswamy Stadium':'M Chinnaswamy Stadium','M Chinnaswamy Stadium':'M Chinnaswamy Stadium',
    'Eden Gardens':'Eden Gardens','Arun Jaitley Stadium':'Arun Jaitley Stadium',
    'Rajiv Gandhi International Stadium':'Rajiv Gandhi Intl Stadium',
    'Sawai Mansingh Stadium':'Sawai Mansingh Stadium',
    'Maharaja Yadavindra Singh International Cricket Stadium':'Maharaja Yadavindra Singh Stadium',
    'Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium':'BRSABV Ekana Cricket Stadium',
    'Narendra Modi Stadium':'Narendra Modi Stadium',
    'Shaheed Veer Narayan Singh International Stadium':'SVNS Intl Cricket Stadium',
    'Himachal Pradesh Cricket Association Stadium':'HPCA Cricket Stadium',
    'Barsapara Cricket Stadium':'ACA Cricket Stadium',
}
def short_venue(v):
    if not isinstance(v,str): return v
    head = v.split(',')[0].strip()
    if head in VENUE_SHORT: return VENUE_SHORT[head]
    for f,s in VENUE_SHORT.items():
        if f.lower() in head.lower() or head.lower() in f.lower(): return s
    return head

def update_elo(w,l,k=32):
    exp = 1/(1+10**((l-w)/400))
    return w+k*(1-exp), l+k*(0-(1-exp))

def form(t, hist, n=5):
    recent = [m for m in hist if m["team1"]==t or m["team2"]==t][-n:]
    return sum(1 for m in recent if m["winner"]==t)/len(recent) if recent else 0.5

def h2h(t1,t2,hist):
    h = [m for m in hist if {m["team1"],m["team2"]}=={t1,t2}]
    return sum(1 for m in h if m["winner"]==t1)/len(h) if h else 0.5

def venue_stats(t,v,hist):
    vm = [m for m in hist if m["venue"]==v]
    tv = [m for m in vm if m["team1"]==t or m["team2"]==t]
    tv_wr = sum(1 for m in tv if m["winner"]==t)/len(tv) if tv else 0.5
    if vm:
        bf = sum(1 for m in vm if (m["toss_decision"]=="bat" and m["toss_winner"]==m["winner"])
                 or (m["toss_decision"]=="field" and m["toss_winner"]!=m["winner"]))
        return tv_wr, bf/len(vm)
    return tv_wr, 0.5

def is_home(t,v):
    h = HOME_GROUNDS.get(t,""); s = SECONDARY_GROUNDS.get(t,"")
    vl = v.lower() if isinstance(v,str) else ""
    if h and h.lower() in vl: return 1
    if s and s.lower() in vl: return 1
    return 0


def build_feature_row(t1, t2, v, tw, td, mid, elo, hist, strength_fn, winner=None):
    t1_str = strength_fn(t1, mid); t2_str = strength_fn(t2, mid)
    f1 = form(t1, hist); f2 = form(t2, hist)
    vwr1, bfp = venue_stats(t1, v, hist); vwr2, _ = venue_stats(t2, v, hist)
    feat = {
        "team1_elo": elo[t1],"team2_elo": elo[t2],"elo_diff": elo[t1]-elo[t2],
        "team1_form": f1,"team2_form": f2,"form_diff": f1-f2,
        "h2h_team1_wr": h2h(t1,t2,hist),
        "team1_venue_wr": vwr1,"team2_venue_wr": vwr2,"bat_first_pct": bfp,
        "toss_winner_is_team1": 1 if tw==t1 else 0,
        "toss_chose_bat": 1 if td=="bat" else 0,
        "team1_home": is_home(t1,v),"team2_home": is_home(t2,v),
        "team1_bat_sr": t1_str["batting_sr"],"team1_bowl_econ": t1_str["bowling_econ"],
        "team1_experience": t1_str["experience"],"team1_avg_runs": t1_str["avg_runs"],
        "team2_bat_sr": t2_str["batting_sr"],"team2_bowl_econ": t2_str["bowling_econ"],
        "team2_experience": t2_str["experience"],"team2_avg_runs": t2_str["avg_runs"],
        "bat_sr_diff": t1_str["batting_sr"]-t2_str["batting_sr"],
        "bowl_econ_diff": t1_str["bowling_econ"]-t2_str["bowling_econ"],
        "experience_diff": t1_str["experience"]-t2_str["experience"],
    }
    if winner is not None:
        feat["team1_wins"] = 1 if winner==t1 else 0
    return feat


def main():
    t_start = time.time()

    # ── Load data ─────────────────────────────────────────────
    matches = pd.read_csv(DATA_DIR/"matches.csv")
    player_ipl = pd.read_csv(DATA_DIR/"player_ipl_stats.csv")
    player_lt = pd.read_csv(DATA_DIR/"player_lifetime_stats.csv")
    aliases = pd.read_csv(DATA_DIR/"team_aliases.csv")
    alias_map = {r["alias_name"].strip().lower(): r["team_alias"].strip() for _,r in aliases.iterrows()}
    norm = lambda n: alias_map.get(str(n).strip().lower(), str(n).strip()) if pd.notna(n) else n
    for c in ["team1","team2","winner","toss_winner"]:
        matches[c] = matches[c].apply(norm)
    matches = matches[matches["result"]=="win"].reset_index(drop=True)
    matches["date"] = pd.to_datetime(matches["date"])
    matches = matches.sort_values("date").reset_index(drop=True)

    # ── Playing XI from both cricsheet zips ───────────────────
    xi_map = {}
    for zp in [DATA_DIR/"cricsheet_cache"/"all_male_json.zip", DATA_DIR/"all_json.zip"]:
        if not zp.exists(): continue
        with zipfile.ZipFile(zp) as z:
            for fn in z.namelist():
                if not fn.endswith(".json"): continue
                try:
                    d = json.loads(z.read(fn))
                    info = d.get("info",{})
                    if "Indian Premier League" not in info.get("event",{}).get("name",""): continue
                    mid = int(fn.replace(".json",""))
                    if mid in xi_map: continue
                    xi_map[mid] = {norm(t): p for t,p in info.get("players",{}).items()}
                except: continue
    print(f"XI loaded: {len(xi_map)} matches")

    # ── Player stats ──────────────────────────────────────────
    ipl_s = {r["player"]: {
        "batting_sr": r["batting_sr"] if pd.notna(r["batting_sr"]) else 0,
        "bowling_econ": r["bowling_econ"] if pd.notna(r["bowling_econ"]) else 0,
        "experience": r["ipl_experience"] if pd.notna(r["ipl_experience"]) else 0,
        "avg_runs": r["avg_runs"] if pd.notna(r["avg_runs"]) else 0,
    } for _,r in player_ipl.iterrows()}
    lt_s = {r["player_name"]: {
        "batting_sr": r["overall_batting_sr"] if pd.notna(r["overall_batting_sr"]) else 0,
        "bowling_econ": r["overall_bowling_econ"] if pd.notna(r["overall_bowling_econ"]) else 0,
        "experience": r["overall_matches"] if pd.notna(r["overall_matches"]) else 0,
        "avg_runs": r["overall_batting_avg"] if pd.notna(r["overall_batting_avg"]) else 0,
    } for _,r in player_lt.iterrows()}
    def ps(n): return ipl_s.get(n) or lt_s.get(n) or DEFAULT_STATS.copy()
    def strength(team, mid):
        xi = xi_map.get(mid,{}).get(team,[])
        if not xi: return DEFAULT_STATS.copy()
        ss = [ps(p) for p in xi]
        return {k: float(np.mean([s[k] for s in ss])) for k in DEFAULT_STATS}

    # ── Bootstrap: build training set from all pre-2026 matches ───
    SEASON_START = pd.Timestamp("2026-03-01")
    elo = defaultdict(lambda: 1500.0)
    hist = []
    train_rows = []

    pre_2026 = matches[matches["date"] < SEASON_START]
    season_2026 = matches[matches["date"] >= SEASON_START].reset_index(drop=True)
    print(f"Pre-2026: {len(pre_2026)} | 2026: {len(season_2026)}")

    for _, row in pre_2026.iterrows():
        t1, t2 = row["team1"], row["team2"]
        v, w = row["venue"], row["winner"]
        tw = row["toss_winner"]; td = (row.get("toss_decision","") or "").lower()
        mid = row["match_id"]
        feat = build_feature_row(t1,t2,v,tw,td,mid,elo,hist,strength,winner=w)
        train_rows.append(feat)
        hist.append({"team1":t1,"team2":t2,"winner":w,"venue":v,"toss_winner":tw,"toss_decision":td})
        nw, nl = update_elo(elo[w], elo[t2 if w==t1 else t1])
        elo[w] = nw; elo[t2 if w==t1 else t1] = nl

    feature_cols = [c for c in train_rows[0].keys() if c != "team1_wins"]

    # ── Rolling retrain through 2026 ──────────────────────────
    rows_out = []
    correct = 0; total = 0

    def fit_model(rows):
        df = pd.DataFrame(rows)
        X = df[feature_cols]; y = df["team1_wins"]
        m = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05,
                          subsample=0.8, colsample_bytree=0.8, random_state=42,
                          eval_metric="logloss", verbosity=0, n_jobs=4)
        m.fit(X, y)
        return m

    print(f"\nStarting rolling retrain through {len(season_2026)} matches...")
    print(f"(each iteration retrains XGBoost on current cumulative data)")

    for i, row in season_2026.iterrows():
        # Step 1: Retrain on current cumulative training set
        model = fit_model(train_rows)

        # Step 2: Predict this match
        t1, t2 = row["team1"], row["team2"]
        v, w = row["venue"], row["winner"]
        tw = row["toss_winner"]; td = (row.get("toss_decision","") or "").lower()
        mid = row["match_id"]
        feat_pred = build_feature_row(t1,t2,v,tw,td,mid,elo,hist,strength)
        X1 = pd.DataFrame([feat_pred])[feature_cols]
        prob_t1 = float(model.predict_proba(X1)[0,1])
        predicted = t1 if prob_t1 >= 0.5 else t2
        actual = w if w else "No Result"

        rows_out.append({
            "match_no": i+1,
            "date": row["date"].to_pydatetime(),
            "team1": t1,"team2": t2,"venue": short_venue(v),
            "toss_winner": tw if isinstance(tw,str) else "",
            "toss_decision": td.capitalize() if td else "",
            "predicted": predicted,"prob_t1": round(prob_t1,3),
            "actual": actual,
        })
        if actual != "No Result":
            if predicted == actual: correct += 1
            total += 1

        # Step 3: Match completes -> add to training set + update Elo/history
        if w:
            feat_train = build_feature_row(t1,t2,v,tw,td,mid,elo,hist,strength,winner=w)
            train_rows.append(feat_train)
            hist.append({"team1":t1,"team2":t2,"winner":w,"venue":v,"toss_winner":tw,"toss_decision":td})
            nw, nl = update_elo(elo[w], elo[t2 if w==t1 else t1])
            elo[w] = nw; elo[t2 if w==t1 else t1] = nl

        if (i+1) % 10 == 0:
            print(f"  ... match {i+1}/{len(season_2026)} done (acc so far: {correct}/{total})")

    elapsed = time.time() - t_start
    print(f"\n=== RESULTS ===")
    print(f"Rolling-retrain XGBoost accuracy: {correct}/{total} = {round(100*correct/total,1)}%")
    print(f"Elapsed: {elapsed:.1f}s ({elapsed/len(season_2026):.1f}s/match)")

    print("\nSample predictions:")
    for r in rows_out[:5] + rows_out[-5:]:
        m = "OK" if r["predicted"]==r["actual"] else ("? " if r["actual"]=="No Result" else "XX")
        print(f"  {m} M{r['match_no']:>2} {r['date'].strftime('%m-%d')} {r['team1']:>4}vs{r['team2']:<4} P:{r['predicted']:>4}({r['prob_t1']*100:>5.1f}%) A:{r['actual']}")

    # ── Write to Excel ────────────────────────────────────────
    target = XLSX
    try:
        wb = load_workbook(XLSX)
    except PermissionError:
        bak = XLSX.with_name(XLSX.stem + "_NEW.xlsx")
        if not bak.exists(): shutil.copy(XLSX, bak)
        wb = load_workbook(bak)
        target = bak

    ws = wb["Predictions Tracker"]
    for r in rows_out:
        ridx = r["match_no"] + 1
        ws.cell(row=ridx, column=1, value=r["match_no"])
        ws.cell(row=ridx, column=2, value=r["date"])
        ws.cell(row=ridx, column=3, value=r["team1"])
        ws.cell(row=ridx, column=4, value=r["team2"])
        ws.cell(row=ridx, column=5, value=r["venue"])
        ws.cell(row=ridx, column=6, value=r["toss_winner"])
        ws.cell(row=ridx, column=7, value=r["toss_decision"])
        ws.cell(row=ridx, column=8, value=r["predicted"])
        ws.cell(row=ridx, column=9, value=r["actual"])
    try:
        wb.save(target)
        print(f"\nWrote {len(rows_out)} rows -> {target}")
    except PermissionError:
        bak = XLSX.with_name(XLSX.stem + "_NEW.xlsx")
        wb.save(bak)
        print(f"\nFile locked, wrote to {bak}")


if __name__ == "__main__":
    main()
