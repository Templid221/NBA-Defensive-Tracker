import os
import numpy as np
import pandas as pd

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

SEASON = "2022-23"
SCORES = f"defender_scores_v2_{SEASON}.csv"
BIO_CACHE = f"biostats_{SEASON}.csv"
MIN_POSS = 1000

# ---- 1. Load defender scores -------------------------------------------------
if not os.path.exists(SCORES):
    raise SystemExit(f"Could not find {SCORES} in this folder. Run scores_v3.py first.")
d = pd.read_csv(SCORES)

# ---- 2. Load height data (cached after the first download) ------------------
if os.path.exists(BIO_CACHE):
    bio = pd.read_csv(BIO_CACHE)
    print(f"Loaded cached bio stats from {BIO_CACHE}")
else:
    try:
        from nba_api.stats.endpoints import leaguedashplayerbiostats
        bio = leaguedashplayerbiostats.LeagueDashPlayerBioStats(
            season=SEASON,
            season_type_all_star="Regular Season",
            timeout=120,
        ).get_data_frames()[0]
    except Exception as e:
        raise SystemExit(
            "Could not download bio stats from the NBA API.\n"
            f"Error: {e}\n"
            "Wait a minute and run the script again."
        )
    bio.to_csv(BIO_CACHE, index=False)
    print(f"Downloaded bio stats and saved to {BIO_CACHE}")

print("Bio stats columns:", bio.columns.tolist())

# ---- 3. Get height in inches -------------------------------------------------
def parse_height(text):
    """Turn '6-8' into 80 inches."""
    try:
        feet, inches = str(text).split("-")
        return int(feet) * 12 + int(inches)
    except Exception:
        return np.nan

if "PLAYER_HEIGHT_INCHES" in bio.columns:
    bio["HEIGHT_IN"] = pd.to_numeric(bio["PLAYER_HEIGHT_INCHES"], errors="coerce")
elif "PLAYER_HEIGHT" in bio.columns:
    bio["HEIGHT_IN"] = bio["PLAYER_HEIGHT"].map(parse_height)
else:
    raise SystemExit("No height column found. Send the 'Bio stats columns' line above to Claude.")

bio = bio[["PLAYER_ID", "HEIGHT_IN"]].dropna().drop_duplicates("PLAYER_ID")

# ---- 4. Merge with scores ----------------------------------------------------
x = d[d["poss"] >= MIN_POSS].merge(bio, left_on="DEF_PLAYER_ID",
                                   right_on="PLAYER_ID", how="left")
missing = x["HEIGHT_IN"].isna().sum()
print(f"\nDefenders with >= {MIN_POSS} possessions: {len(x)}  (missing height: {missing})")
x = x.dropna(subset=["HEIGHT_IN"]).copy()

# ---- 5. Is the score related to height? --------------------------------------
r = x["score_per100"].corr(x["HEIGHT_IN"])
print(f"\nCorrelation of score with height: {r:.3f}  (r squared = {r*r:.2f})")

# ---- 6. Average score by height group ----------------------------------------
bins = [0, 76, 79, 82, 99]
labels = ["G: 6'4\" and under", "W: 6'5\"-6'7\"", "F: 6'8\"-6'10\"", "C: 6'11\" and up"]
x["group"] = pd.cut(x["HEIGHT_IN"], bins=bins, labels=labels)
print("\nScore per 100 by height group:")
print(x.groupby("group", observed=True)["score_per100"]
        .agg(count="count", mean="mean", std="std").round(2))

# ---- 7. Two adjustments ------------------------------------------------------
# (a) subtract the group average
x["adj_group"] = x["score_per100"] - x.groupby("group", observed=True)["score_per100"].transform("mean")
# (b) remove a straight-line trend with height
slope, intercept = np.polyfit(x["HEIGHT_IN"], x["score_per100"], 1)
x["adj_linear"] = x["score_per100"] - (intercept + slope * x["HEIGHT_IN"])
print(f"\nStraight-line fit: score changes by {slope:.2f} per 100 for each extra inch of height")

r_after = x["adj_group"].corr(x["HEIGHT_IN"])
print(f"Correlation of group-adjusted score with height: {r_after:.3f}")

# ---- 8. Within-group rankings ------------------------------------------------
x["height"] = x["HEIGHT_IN"].astype(int).map(lambda i: f"{i // 12}'{i % 12}\"")
x = x.sort_values("adj_group")
cols = ["DEF_PLAYER_NAME", "height", "poss", "score_per100", "adj_group", "adj_linear", "group"]
print("\nBest vs. same-height-group peers:")
print(x[cols].head(10).round(2).to_string(index=False))
print("\nWorst vs. same-height-group peers:")
print(x[cols].tail(10).round(2).to_string(index=False))

x.to_csv(f"defender_scores_with_height_{SEASON}.csv", index=False)
print(f"\nSaved defender_scores_with_height_{SEASON}.csv")