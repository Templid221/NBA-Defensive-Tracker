import os
import numpy as np
import pandas as pd

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

YOY = "yoy_scores_all_seasons.csv"
MIN_POSS = 1000
FOCUS = "2022-23"          # season used for the spot-check table

# Opponent traits (column in the bio stats file -> name used here)
TRAITS = {
    "HEIGHT_IN": "guarded_height",   # height in inches
    "USG_PCT": "guarded_usg",        # usage rate (how much of the offense he uses)
    "AST_PCT": "guarded_ast",        # assist rate (ball handlers / playmakers)
    "DREB_PCT": "guarded_dreb",      # defensive rebound rate (bigs)
}
MODEL_A = ["guarded_height"]
MODEL_B = list(TRAITS.values())

SPOT = ["Brook Lopez", "Jaren Jackson Jr.", "Evan Mobley", "Rudy Gobert",
        "Bam Adebayo", "Jrue Holiday", "Herbert Jones", "Alex Caruso",
        "Derrick White", "Mikal Bridges", "Marcus Smart", "Eric Gordon",
        "Gordon Hayward", "Drew Eubanks"]

if not os.path.exists(YOY):
    raise SystemExit(f"Could not find {YOY}. Run year_over_year.py first.")
scores = pd.read_csv(YOY)
seasons = sorted(scores["season"].unique())


# ---- Opponent traits for each player ---------------------------------------------
def load_bio(season):
    bio = pd.read_csv(f"biostats_{season}.csv")
    if "PLAYER_HEIGHT_INCHES" not in bio.columns:
        raise SystemExit(f"biostats_{season}.csv has no PLAYER_HEIGHT_INCHES column.")
    bio["HEIGHT_IN"] = pd.to_numeric(bio["PLAYER_HEIGHT_INCHES"], errors="coerce")
    missing = [c for c in TRAITS if c not in bio.columns]
    if missing:
        print("Missing columns:", missing)
        print("Columns available:", bio.columns.tolist())
        raise SystemExit("Send these two lines to Claude.")
    return bio[["PLAYER_ID"] + list(TRAITS)].drop_duplicates("PLAYER_ID")


def guarded_traits(season):
    """Possession-weighted average of each trait over the players a defender guards."""
    m = pd.read_csv(f"matchups_{season}.csv",
                    usecols=["OFF_PLAYER_ID", "DEF_PLAYER_ID", "PARTIAL_POSS"])
    m = m.merge(load_bio(season), left_on="OFF_PLAYER_ID", right_on="PLAYER_ID", how="left")
    out = None
    for col, name in TRAITS.items():
        mm = m.dropna(subset=[col])
        w = mm["PARTIAL_POSS"]
        num = (mm[col] * w).groupby(mm["DEF_PLAYER_ID"]).sum()
        den = w.groupby(mm["DEF_PLAYER_ID"]).sum()
        g = (num / den).rename(name)
        out = g.to_frame() if out is None else out.join(g)
    return out.reset_index()


# ---- Regression: remove the part of the score explained by the opponent mix --------
def ols(df, cols):
    X = df[cols].values
    y = df["score_per100"].values
    Z = (X - X.mean(axis=0)) / X.std(axis=0)           # standardized predictors
    A = np.column_stack([np.ones(len(df)), Z])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    r2 = 1 - resid.var() / y.var()
    n, k = len(df), len(cols)
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - k - 1)
    return resid, r2, adj_r2, beta[1:]


frames, fit_rows, coef_rows = [], [], []
for s in seasons:
    d = scores[(scores["season"] == s) & (scores["poss"] >= MIN_POSS)].copy()
    d = d.drop(columns=["guarded_height"], errors="ignore")
    d = d.merge(guarded_traits(s), on="DEF_PLAYER_ID", how="left")
    d = d.dropna(subset=MODEL_B).copy()

    d["adj_A"], r2_a, adj_a, _ = ols(d, MODEL_A)
    d["adj_B"], r2_b, adj_b, coefs = ols(d, MODEL_B)
    fit_rows.append({"season": s, "n": len(d),
                     "r2 height only (A)": r2_a,
                     "adj r2 all four (B)": adj_b})
    coef_rows.append(dict(zip(["season"] + MODEL_B, [s] + list(coefs))))
    for col in ["score_per100", "adj_A", "adj_B"]:
        d[f"rank_{col}"] = d[col].rank(method="min").astype(int)
    d["season"] = s
    frames.append(d)

print("How much of the score variance is explained by who a defender guards:")
print(pd.DataFrame(fit_rows).round(2).to_string(index=False))

print("\nEffect of each opponent trait in model B (score change per 100 for a")
print("one-standard-deviation higher average among the players he guards):")
print(pd.DataFrame(coef_rows).round(2).to_string(index=False))

allx = pd.concat(frames, ignore_index=True)


# ---- Does the leftover score still persist from season to season? ------------------
rows = []
for a, b in zip(seasons, seasons[1:]):
    j = (allx[allx["season"] == a].merge(allx[allx["season"] == b],
                                         on="DEF_PLAYER_ID", suffixes=("_a", "_b")))
    for label, col in [("raw score", "score_per100"),
                       ("A: adjusted for opponent height", "adj_A"),
                       ("B: adjusted for height, usage, assists, rebounds", "adj_B")]:
        rows.append({"seasons": f"{a} -> {b}", "score": label, "n": len(j),
                     "correlation": j[f"{col}_a"].corr(j[f"{col}_b"])})
print("\nYear-over-year correlation of each version:")
print(pd.DataFrame(rows).round(2).to_string(index=False))


# ---- Spot check -----------------------------------------------------------------------
f = allx[allx["season"] == FOCUS]
spot = f[f["DEF_PLAYER_NAME"].isin(SPOT)].sort_values("rank_adj_B")
cols = ["DEF_PLAYER_NAME", "poss", "score_per100", "rank_score_per100",
        "rank_adj_A", "rank_adj_B", "adj_B"]
print(f"\nSpot check, {FOCUS} (rank out of {len(f)}; 1 = most suppression):")
print(spot[cols].rename(columns={"rank_score_per100": "rank_raw"}).round(2).to_string(index=False))

print(f"\nBest 10 under model B, {FOCUS}:")
print(f.sort_values("adj_B")[["DEF_PLAYER_NAME", "poss", "score_per100", "adj_B"]].head(10).round(2).to_string(index=False))
print(f"\nWorst 10 under model B, {FOCUS}:")
print(f.sort_values("adj_B")[["DEF_PLAYER_NAME", "poss", "score_per100", "adj_B"]].tail(10).round(2).to_string(index=False))

allx.to_csv("rich_role_scores_all_seasons.csv", index=False)
print("\nSaved rich_role_scores_all_seasons.csv")