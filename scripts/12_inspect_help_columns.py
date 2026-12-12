import os
import numpy as np
import pandas as pd

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

SEASON = "2022-23"
MATCHUPS = f"matchups_{SEASON}.csv"
SCORES = f"defender_scores_v2_2022-23.csv"
BIO = f"biostats_{SEASON}.csv"
MIN_POSS = 1000

# Works whether it is run from the project folder or from the data folder
if not os.path.exists(MATCHUPS) and os.path.isdir("data"):
    os.chdir("data")
if not os.path.exists(MATCHUPS):
    raise SystemExit(f"Could not find {MATCHUPS}. Run this from the project folder or the data folder.")

m = pd.read_csv(MATCHUPS)
need = ["HELP_BLK", "HELP_FGM", "HELP_FGA", "HELP_FG_PERC",
        "MATCHUP_BLK", "MATCHUP_FGM", "MATCHUP_FGA"]
missing = [c for c in need if c not in m.columns]
if missing:
    print("Missing columns:", missing)
    print("Columns available:", m.columns.tolist())
    raise SystemExit("Send these two lines to Claude.")

# ---- 1. What do the columns look like? --------------------------------------------------
rows = []
for c in ["HELP_BLK", "HELP_FGM", "HELP_FGA", "HELP_FG_PERC", "MATCHUP_BLK", "MATCHUP_FGA"]:
    s = m[c]
    rows.append({"column": c,
                 "share not missing": s.notna().mean(),
                 "share above 0": (s.fillna(0) > 0).mean(),
                 "mean": s.mean(),
                 "99th percentile": s.quantile(0.99),
                 "max": s.max(),
                 "league total": s.sum()})
print("1. Basic look at the columns (all matchup rows):")
print(pd.DataFrame(rows).round(3).to_string(index=False))

# ---- 2. Internal consistency ------------------------------------------------------------------
has = m[m["HELP_FGA"] > 0]
print("\n2. Consistency checks:")
print(f"  rows with HELP_FGA > 0: {len(has):,} of {len(m):,}")
print(f"  HELP_FGM <= HELP_FGA in {(m['HELP_FGM'].fillna(0) <= m['HELP_FGA'].fillna(0)).mean():.1%} of rows")
if len(has):
    calc = has["HELP_FGM"] / has["HELP_FGA"]
    print(f"  HELP_FG_PERC equals HELP_FGM / HELP_FGA in "
          f"{((has['HELP_FG_PERC'] - calc).abs() < 0.01).mean():.1%} of those rows")
    print(f"  HELP_FGA is larger than MATCHUP_FGA in {(has['HELP_FGA'] > has['MATCHUP_FGA']).mean():.1%} of those rows")
print(f"  correlation of HELP_FGA with MATCHUP_FGA: {m['HELP_FGA'].corr(m['MATCHUP_FGA']):.2f}")
print(f"  correlation of HELP_BLK with MATCHUP_BLK: {m['HELP_BLK'].corr(m['MATCHUP_BLK']):.2f}")

# ---- 3. Which player do the help numbers belong to? -----------------------------------
agg = dict(poss=("PARTIAL_POSS", "sum"), help_blk=("HELP_BLK", "sum"),
           help_fga=("HELP_FGA", "sum"), help_fgm=("HELP_FGM", "sum"),
           blk=("MATCHUP_BLK", "sum"))
by_def = m.groupby(["DEF_PLAYER_ID", "DEF_PLAYER_NAME"]).agg(**agg).reset_index()
by_off = m.groupby(["OFF_PLAYER_ID", "OFF_PLAYER_NAME"]).agg(**agg).reset_index()

print("\n3a. Totals added up by DEFENDER (top 12 by HELP_BLK):")
print(by_def.sort_values("help_blk", ascending=False).head(12).round(1).to_string(index=False))
print("\n3b. Totals added up by OFFENSIVE PLAYER (top 12 by HELP_BLK):")
print(by_off.sort_values("help_blk", ascending=False).head(12).round(1).to_string(index=False))
print("\n   If 3a is mostly rim protectors and 3b is not, the help numbers belong to the defender.")

# ---- 4. A few extreme rows to read by hand ---------------------------------------------------
cols = ["OFF_PLAYER_NAME", "DEF_PLAYER_NAME", "PARTIAL_POSS", "MATCHUP_FGA",
        "MATCHUP_BLK", "HELP_BLK", "HELP_FGA", "HELP_FGM"]
print("\n4. Ten matchup rows with the most HELP_BLK:")
print(m.sort_values("HELP_BLK", ascending=False)[cols].head(10).to_string(index=False))

# ---- 5. Do a defender's help numbers relate to his matchup score? ---------------------------
if os.path.exists(SCORES):
    sc = pd.read_csv(SCORES)[["DEF_PLAYER_ID", "score_per100"]]
    d = by_def.merge(sc, on="DEF_PLAYER_ID")
    d = d[d["poss"] >= MIN_POSS].copy()
    d["help_blk_per100"] = 100 * d["help_blk"] / d["poss"]
    d["help_fga_per100"] = 100 * d["help_fga"] / d["poss"]
    d["blk_per100"] = 100 * d["blk"] / d["poss"]
    print(f"\n5. Defenders with at least {MIN_POSS} possessions: {len(d)}")
    print("  correlation of matchup score with:")
    for c in ["help_blk_per100", "help_fga_per100", "blk_per100"]:
        print(f"    {c:18s} {d['score_per100'].corr(d[c]):+.2f}")
    if os.path.exists(BIO):
        bio = pd.read_csv(BIO)[["PLAYER_ID", "PLAYER_HEIGHT_INCHES"]]
        dd = d.merge(bio, left_on="DEF_PLAYER_ID", right_on="PLAYER_ID")
        print("  correlation of the defender's own height with:")
        for c in ["help_blk_per100", "help_fga_per100", "blk_per100"]:
            print(f"    {c:18s} {dd['PLAYER_HEIGHT_INCHES'].corr(dd[c]):+.2f}")
    top = d.sort_values("help_blk_per100", ascending=False).head(12)
    print("\n  Defenders with the most help blocks per 100 possessions:")
    print(top[["DEF_PLAYER_NAME", "poss", "help_blk_per100", "help_fga_per100",
               "score_per100"]].round(2).to_string(index=False))
else:
    print(f"\n5. Skipped (could not find {SCORES}).")

by_def.to_csv("help_totals_by_defender_2022-23.csv", index=False)
print("\nSaved help_totals_by_defender_2022-23.csv")