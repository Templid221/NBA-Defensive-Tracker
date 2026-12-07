import os
import numpy as np
import pandas as pd

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

SEASON = "2022-23"
MATCHUPS = f"matchups_{SEASON}.csv"
BIO = f"biostats_{SEASON}.csv"
SCORES = f"defender_scores_v2_{SEASON}.csv"
MIN_POSS = 1000

for f in (MATCHUPS, BIO, SCORES):
    if not os.path.exists(f):
        raise SystemExit(f"Could not find {f} in this folder.")

m = pd.read_csv(MATCHUPS, usecols=["OFF_PLAYER_ID", "DEF_PLAYER_ID", "PARTIAL_POSS"])
bio = pd.read_csv(BIO)[["PLAYER_ID", "PLAYER_HEIGHT_INCHES"]].dropna()
bio = bio.drop_duplicates("PLAYER_ID").rename(columns={"PLAYER_HEIGHT_INCHES": "HEIGHT_IN"})
d = pd.read_csv(SCORES)

# ---- 1. Average height of the players each defender guards -------------------
m = m.merge(bio, left_on="OFF_PLAYER_ID", right_on="PLAYER_ID", how="left")
coverage = m.loc[m["HEIGHT_IN"].notna(), "PARTIAL_POSS"].sum() / m["PARTIAL_POSS"].sum()
print(f"Share of matchup possessions with a known opponent height: {coverage:.1%}")

m = m.dropna(subset=["HEIGHT_IN"]).copy()
m["H_X_POSS"] = m["HEIGHT_IN"] * m["PARTIAL_POSS"]
g = m.groupby("DEF_PLAYER_ID").agg(h_x_poss=("H_X_POSS", "sum"),
                                   poss_h=("PARTIAL_POSS", "sum"))
g["guarded_height"] = g["h_x_poss"] / g["poss_h"]
g = g[["guarded_height"]].reset_index()

# ---- 2. Merge with scores and the defender's own height ----------------------
x = (d[d["poss"] >= MIN_POSS]
       .merge(g, on="DEF_PLAYER_ID", how="left")
       .merge(bio, left_on="DEF_PLAYER_ID", right_on="PLAYER_ID", how="left")
       .rename(columns={"HEIGHT_IN": "own_height"}))
x = x.dropna(subset=["guarded_height", "own_height"]).copy()
print(f"Defenders analyzed (>= {MIN_POSS} possessions): {len(x)}")

# ---- 3. How well does each role measure explain the score? -------------------
def fit(cols):
    """Ordinary least squares. Returns r squared and the residuals."""
    X = np.column_stack([np.ones(len(x))] + [x[c].values for c in cols])
    y = x["score_per100"].values
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    r2 = 1 - resid.var() / y.var()
    return r2, resid, beta

r2_own, _, _ = fit(["own_height"])
r2_guard, resid_guard, beta_guard = fit(["guarded_height"])
r2_both, resid_both, _ = fit(["own_height", "guarded_height"])

print("\nShare of the variance in score explained by:")
print(f"  defender's own height:                    {r2_own:.2f}")
print(f"  average height of players he guards:      {r2_guard:.2f}")
print(f"  both together:                            {r2_both:.2f}")
print(f"\nCorrelation of score with guarded height: "
      f"{x['score_per100'].corr(x['guarded_height']):.3f}")
print(f"Score changes by {beta_guard[1]:.2f} per 100 for each extra inch "
      f"in the average height of the players he guards")

# ---- 4. Role-adjusted score --------------------------------------------------
# Remove the part of the score that a straight line in guarded height explains.
x["role_adj"] = resid_guard
x["rank_adj"] = x["role_adj"].rank(method="min").astype(int)   # 1 = most suppression
x["guarded_ht_txt"] = x["guarded_height"].round(1)
x["own_ht_txt"] = x["own_height"].astype(int).map(lambda i: f"{i // 12}'{i % 12}\"")

cols = ["DEF_PLAYER_NAME", "own_ht_txt", "guarded_ht_txt", "poss",
        "score_per100", "role_adj", "rank_adj"]
x = x.sort_values("role_adj")
print("\nBest after role adjustment (most suppression):")
print(x[cols].head(10).round(2).to_string(index=False))
print("\nWorst after role adjustment:")
print(x[cols].tail(10).round(2).to_string(index=False))

# ---- 5. Spot check on well-known defenders -----------------------------------
names = ["Brook Lopez", "Jaren Jackson Jr.", "Evan Mobley", "Rudy Gobert",
         "Bam Adebayo", "Jrue Holiday", "Herbert Jones", "Alex Caruso",
         "Derrick White", "Draymond Green", "Mikal Bridges", "Marcus Smart",
         "Eric Gordon", "Drew Eubanks"]
spot = x[x["DEF_PLAYER_NAME"].isin(names)].sort_values("role_adj")
print(f"\nSpot check (rank out of {len(x)}; 1 = most suppression):")
print(spot[cols].round(2).to_string(index=False))

x.to_csv(f"defender_scores_role_adjusted_{SEASON}.csv", index=False)
print(f"\nSaved defender_scores_role_adjusted_{SEASON}.csv")