import os
import numpy as np
import pandas as pd

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

YOY = "yoy_scores_all_seasons.csv"
REPS = 2000
rng = np.random.default_rng(42)

if not os.path.exists(YOY):
    raise SystemExit(f"Could not find {YOY}. Run year_over_year.py first.")

scores = pd.read_csv(YOY)
seasons = sorted(scores["season"].unique())


# ---- Team for each player in each season (from the bio stats files) ----------
def load_team(season):
    path = f"biostats_{season}.csv"
    if not os.path.exists(path):
        raise SystemExit(f"Could not find {path}. Run year_over_year.py first.")
    t = pd.read_csv(path)[["PLAYER_ID", "TEAM_ID", "TEAM_ABBREVIATION"]]
    return t.drop_duplicates("PLAYER_ID", keep="last")


teams = {s: load_team(s) for s in seasons}


# ---- Bootstrap helpers ----------------------------------------------------------
def boot_corrs(a, b):
    """Correlation of a and b over REPS resamples of the defenders."""
    n = len(a)
    idx = rng.integers(0, n, size=(REPS, n))
    A, B = a[idx], b[idx]
    A = A - A.mean(axis=1, keepdims=True)
    B = B - B.mean(axis=1, keepdims=True)
    return (A * B).sum(axis=1) / np.sqrt((A ** 2).sum(axis=1) * (B ** 2).sum(axis=1))


def summarize(df, metric):
    a, b = df[f"{metric}_a"].values, df[f"{metric}_b"].values
    if len(df) < 10:
        return len(df), np.nan, np.nan, np.nan, None
    r = np.corrcoef(a, b)[0, 1]
    boots = boot_corrs(a, b)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return len(df), r, lo, hi, boots


def report(df, label):
    print(f"\n=== {label} ===")
    rows = []
    store = {}
    for metric in ["role_adj", "score_per100"]:
        for group, sub in [("stayed on same team", df[~df["moved"]]),
                           ("changed teams", df[df["moved"]])]:
            n, r, lo, hi, boots = summarize(sub, metric)
            rows.append({"metric": metric, "group": group, "n": n,
                         "correlation": r, "95% low": lo, "95% high": hi})
            store[(metric, group)] = boots
    print(pd.DataFrame(rows).round(2).to_string(index=False))

    s = store[("role_adj", "stayed on same team")]
    m = store[("role_adj", "changed teams")]
    if s is not None and m is not None:
        diff = s - m
        lo, hi = np.percentile(diff, [2.5, 97.5])
        point = (np.corrcoef(df.loc[~df["moved"], "role_adj_a"], df.loc[~df["moved"], "role_adj_b"])[0, 1]
                 - np.corrcoef(df.loc[df["moved"], "role_adj_a"], df.loc[df["moved"], "role_adj_b"])[0, 1])
        print(f"\nRole-adjusted: stayers minus movers = {point:.2f}  (95% range {lo:.2f} to {hi:.2f})")
        print("  A range that includes 0 means the gap could be chance.")


# ---- Build stayer/mover tables for each consecutive pair -------------------------
pairs = []
for a, b in zip(seasons, seasons[1:]):
    sa = scores[scores["season"] == a]
    sb = scores[scores["season"] == b]
    j = sa.merge(sb, on="DEF_PLAYER_ID", suffixes=("_a", "_b"))
    j = j.dropna(subset=["role_adj_a", "role_adj_b"])
    j = (j.merge(teams[a].rename(columns={"PLAYER_ID": "DEF_PLAYER_ID",
                                          "TEAM_ID": "TEAM_ID_a",
                                          "TEAM_ABBREVIATION": "TEAM_a"}),
                 on="DEF_PLAYER_ID", how="left")
           .merge(teams[b].rename(columns={"PLAYER_ID": "DEF_PLAYER_ID",
                                           "TEAM_ID": "TEAM_ID_b",
                                           "TEAM_ABBREVIATION": "TEAM_b"}),
                  on="DEF_PLAYER_ID", how="left"))
    j = j.dropna(subset=["TEAM_ID_a", "TEAM_ID_b"]).copy()
    j["moved"] = j["TEAM_ID_a"] != j["TEAM_ID_b"]
    j["pair"] = f"{a} -> {b}"
    pairs.append(j)
    report(j, f"{a} -> {b}  (>= 1000 possessions in both seasons)")

pooled = pd.concat(pairs, ignore_index=True)
report(pooled, "Both season pairs pooled (some defenders appear twice)")

# ---- Which well-known defenders moved? -----------------------------------------------
movers = pooled[pooled["moved"]].copy()
movers["min_poss"] = movers[["poss_a", "poss_b"]].min(axis=1)
movers = movers.sort_values("min_poss", ascending=False).head(20)
movers["change"] = movers["role_adj_b"] - movers["role_adj_a"]
cols = ["DEF_PLAYER_NAME_a", "pair", "TEAM_a", "TEAM_b", "role_adj_a", "role_adj_b", "change"]
print("\nMovers with the most possessions (role-adjusted score before and after):")
print(movers[cols].rename(columns={"DEF_PLAYER_NAME_a": "defender"}).round(1).to_string(index=False))

pooled.to_csv("team_change_pairs.csv", index=False)
print("\nSaved team_change_pairs.csv")
print("\nNote: the team listed is the player's team at the end of each season, so players")
print("traded mid-season can be misclassified.")