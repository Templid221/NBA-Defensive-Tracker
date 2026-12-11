import os
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

SEASON = "2022-23"

d = pd.read_csv(f"defender_scores_v2_{SEASON}.csv")

# Find the box stats file (the download script names it boxstats_..., but allow box_...)
box_path = next((p for p in [f"boxstats_{SEASON}.csv", f"box_{SEASON}.csv"]
                 if os.path.exists(p)), None)
if box_path is None:
    raise SystemExit("Could not find boxstats_2022-23.csv in this folder.")

box = pd.read_csv(box_path)[["PLAYER_ID", "REB_PCT"]]

# Only defenders with a real sample size
x = d[d["poss"] >= 1000].merge(box, left_on="DEF_PLAYER_ID",
                               right_on="PLAYER_ID", how="inner")
print("Defenders analyzed:", len(x))

# 1. Does the score track rebound rate (a rough stand-in for being a big)?
print("\nCorrelation of score with rebound rate:",
      round(x["score_per100"].corr(x["REB_PCT"]), 3))

# 2. Average score by rebound-rate group
x["group"] = pd.qcut(x["REB_PCT"], 4,
                     labels=["Q1 (lowest reb rate)", "Q2", "Q3", "Q4 (highest reb rate)"])
print("\nAverage score_per100 by rebound-rate group:")
print(x.groupby("group", observed=True)["score_per100"].agg(["count", "mean"]).round(2))

# 3. Rough within-group comparison (exploratory, not the final method)
x["adj_score"] = x["score_per100"] - x.groupby("group", observed=True)["score_per100"].transform("mean")
x = x.sort_values("adj_score")
cols = ["DEF_PLAYER_NAME", "poss", "score_per100", "adj_score", "group"]
print("\nBest vs. same-group peers:")
print(x[cols].head(10).round(2).to_string(index=False))
print("\nWorst vs. same-group peers:")
print(x[cols].tail(10).round(2).to_string(index=False))