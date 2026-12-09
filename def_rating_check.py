import os
import time
import numpy as np
import pandas as pd

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

YOY = "yoy_scores_all_seasons.csv"
SHRUNK = "shrinkage_scores_all_seasons.csv"     # optional
MIN_BOX_POSS = 1000       # minimum on-court possessions for the DEF_RATING side
REPS = 2000
FOCUS = "2022-23"
rng = np.random.default_rng(42)

SPOT = ["Brook Lopez", "Jaren Jackson Jr.", "Evan Mobley", "Rudy Gobert",
        "Bam Adebayo", "Jrue Holiday", "Herbert Jones", "Alex Caruso",
        "Derrick White", "Mikal Bridges", "Marcus Smart", "Eric Gordon",
        "Gordon Hayward", "OG Anunoby"]

if not os.path.exists(YOY):
    raise SystemExit(f"Could not find {YOY}. Run year_over_year.py first.")
scores = pd.read_csv(YOY)
if os.path.exists(SHRUNK):
    sh = pd.read_csv(SHRUNK)[["season", "DEF_PLAYER_ID", "shrunk"]]
    scores = scores.merge(sh, on=["season", "DEF_PLAYER_ID"], how="left")
seasons = sorted(scores["season"].unique())


# ---- Box-score (advanced) stats, cached as CSV after the first download ---------------
def load_box(season):
    path = f"boxstats_{season}.csv"
    if os.path.exists(path):
        return pd.read_csv(path)
    from nba_api.stats.endpoints import leaguedashplayerstats
    print(f"Downloading advanced stats for {season}...")
    df = leaguedashplayerstats.LeagueDashPlayerStats(
        season=season,
        season_type_all_star="Regular Season",
        measure_type_detailed_defense="Advanced",
        timeout=120,
    ).get_data_frames()[0]
    df.to_csv(path, index=False)
    time.sleep(3)
    return df


def team_relative_def_rating(box, season):
    """DEF_RATING minus the team's minutes-weighted average. Only players who stayed
    with one team all season are used, because a traded player's rating blends teams."""
    b = box.copy()
    if "TEAM_COUNT" in b.columns:
        b = b[b["TEAM_COUNT"] == 1].copy()
    else:
        print(f"  ({season}: no TEAM_COUNT column, so traded players are not excluded)")
    b["MIN_TOT"] = b["GP"] * b["MIN"]
    b["W"] = b["DEF_RATING"] * b["MIN_TOT"]
    g = b.groupby("TEAM_ABBREVIATION")[["W", "MIN_TOT"]].sum()
    team = g["W"] / g["MIN_TOT"]
    b["REL_DEF"] = b["DEF_RATING"] - b["TEAM_ABBREVIATION"].map(team)
    b = b[b["POSS"] >= MIN_BOX_POSS]
    return b[["PLAYER_ID", "DEF_RATING", "REL_DEF", "POSS"]]


# ---- Correlation with a bootstrap margin of error ----------------------------------
def corr_ci(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    r = np.corrcoef(a, b)[0, 1]
    idx = rng.integers(0, n, size=(REPS, n))
    A, B = a[idx], b[idx]
    A = A - A.mean(axis=1, keepdims=True)
    B = B - B.mean(axis=1, keepdims=True)
    boots = (A * B).sum(axis=1) / np.sqrt((A ** 2).sum(axis=1) * (B ** 2).sum(axis=1))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return r, lo, hi


merged = {}
for s in seasons:
    try:
        rel = team_relative_def_rating(load_box(s), s)
    except Exception as e:
        print(f"Could not load advanced stats for {s}: {e}")
        print("  (if this was a download problem, wait a minute and run the script again)")
        continue
    d = scores[(scores["season"] == s) & scores["role_adj"].notna()]
    x = d.merge(rel, left_on="DEF_PLAYER_ID", right_on="PLAYER_ID", how="inner")
    merged[s] = x
    print(f"{s}: {len(x)} defenders with both a matchup score and a team-adjusted DEF_RATING")

if not merged:
    raise SystemExit("No seasons could be compared.")

# ---- 1. How well do the matchup scores agree with DEF_RATING? -----------------------
rows = []
metrics = [("raw score", "score_per100"), ("role-adjusted score", "role_adj")]
if "shrunk" in scores.columns:
    metrics.append(("shrunk role-adjusted score", "shrunk"))
for s, x in merged.items():
    for label, col in metrics:
        xx = x.dropna(subset=[col, "REL_DEF"])
        r, lo, hi = corr_ci(xx[col], xx["REL_DEF"])
        rho = xx[col].rank().corr(xx["REL_DEF"].rank())
        rows.append({"season": s, "matchup score": label, "n": len(xx),
                     "correlation": r, "95% low": lo, "95% high": hi, "spearman": rho})
print("\nAgreement between matchup score and team-adjusted DEF_RATING")
print("(both: lower = better defense, so agreement shows up as a positive correlation):")
print(pd.DataFrame(rows).round(2).to_string(index=False))

# ---- 2. Do the two measures treat role the same way? -------------------------------------
rows = []
for s, x in merged.items():
    rows.append({
        "season": s,
        "matchup score vs height of players guarded": x["score_per100"].corr(x["guarded_height"]),
        "DEF_RATING vs height of players guarded": x["REL_DEF"].corr(x["guarded_height"]),
    })
print("\nCorrelation with the average height of the players a defender guards:")
print(pd.DataFrame(rows).round(2).to_string(index=False))

# ---- 3. How stable is team-adjusted DEF_RATING itself? -------------------------------------
rows = []
for a, b in zip(seasons, seasons[1:]):
    if a in merged and b in merged:
        j = merged[a].merge(merged[b], on="DEF_PLAYER_ID", suffixes=("_a", "_b"))
        rows.append({"seasons": f"{a} -> {b}", "n": len(j),
                     "team-adjusted DEF_RATING": j["REL_DEF_a"].corr(j["REL_DEF_b"]),
                     "role-adjusted matchup score": j["role_adj_a"].corr(j["role_adj_b"])})
if rows:
    print("\nYear-over-year correlation (same defenders in both columns):")
    print(pd.DataFrame(rows).round(2).to_string(index=False))

# ---- 4. Spot check ---------------------------------------------------------------------------
if FOCUS in merged:
    f = merged[FOCUS].copy()
    f["rank_matchup"] = f["role_adj"].rank(method="min").astype(int)
    f["rank_def_rating"] = f["REL_DEF"].rank(method="min").astype(int)
    spot = f[f["DEF_PLAYER_NAME"].isin(SPOT)].sort_values("rank_def_rating")
    print(f"\nSpot check, {FOCUS} (rank out of {len(f)}; 1 = best defense):")
    print(spot[["DEF_PLAYER_NAME", "role_adj", "rank_matchup", "REL_DEF", "rank_def_rating"]]
          .rename(columns={"REL_DEF": "team_adj_DEF_RATING"}).round(2).to_string(index=False))

out = pd.concat(merged.values(), ignore_index=True)
out.to_csv("def_rating_comparison_all_seasons.csv", index=False)
print("\nSaved def_rating_comparison_all_seasons.csv")