import os
import time
import numpy as np
import pandas as pd

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

SEASONS = ["2021-22", "2022-23", "2023-24"]
MIN_POSS = 1000
SPOT = ["Brook Lopez", "Jaren Jackson Jr.", "Evan Mobley", "Rudy Gobert",
        "Bam Adebayo", "Jrue Holiday", "Herbert Jones", "Alex Caruso",
        "Derrick White", "Mikal Bridges", "Marcus Smart", "Eric Gordon"]


# ---- Loading (cached as CSV after the first download) ------------------------
def load_matchups(season):
    path = f"matchups_{season}.csv"
    if os.path.exists(path):
        return pd.read_csv(path)
    from nba_api.stats.endpoints import leagueseasonmatchups
    print(f"Downloading matchups for {season} (this can take a minute)...")
    df = leagueseasonmatchups.LeagueSeasonMatchups(
        season=season, season_type_playoffs="Regular Season", timeout=120
    ).get_data_frames()[0]
    df.to_csv(path, index=False)
    time.sleep(3)
    return df


def load_bio(season):
    path = f"biostats_{season}.csv"
    if os.path.exists(path):
        df = pd.read_csv(path)
    else:
        from nba_api.stats.endpoints import leaguedashplayerbiostats
        print(f"Downloading heights for {season}...")
        df = leaguedashplayerbiostats.LeagueDashPlayerBioStats(
            season=season, season_type_all_star="Regular Season", timeout=120
        ).get_data_frames()[0]
        df.to_csv(path, index=False)
        time.sleep(3)
    if "PLAYER_HEIGHT_INCHES" in df.columns:
        df["HEIGHT_IN"] = pd.to_numeric(df["PLAYER_HEIGHT_INCHES"], errors="coerce")
    else:
        def parse(t):
            try:
                f, i = str(t).split("-")
                return int(f) * 12 + int(i)
            except Exception:
                return np.nan
        df["HEIGHT_IN"] = df["PLAYER_HEIGHT"].map(parse)
    return df[["PLAYER_ID", "HEIGHT_IN"]].dropna().drop_duplicates("PLAYER_ID")


# ---- One season of scores (same method as scores_v3.py + role_adjust.py) -----
def season_scores(season):
    m = load_matchups(season)
    bio = load_bio(season)

    tot = (m.groupby("OFF_PLAYER_ID")[["PLAYER_PTS", "PARTIAL_POSS"]].sum()
             .rename(columns={"PLAYER_PTS": "T_PTS", "PARTIAL_POSS": "T_POSS"}))
    m = m.merge(tot, on="OFF_PLAYER_ID")
    m["DEN"] = m["T_POSS"] - m["PARTIAL_POSS"]
    m = m[m["DEN"] > 0].copy()
    m["BASE_PPP"] = (m["T_PTS"] - m["PLAYER_PTS"]) / m["DEN"]
    m["EXCESS"] = m["PLAYER_PTS"] - m["BASE_PPP"] * m["PARTIAL_POSS"]
    zero_sum = 100 * m["EXCESS"].sum() / m["PARTIAL_POSS"].sum()

    # average height of the players each defender guards
    m = m.merge(bio, left_on="OFF_PLAYER_ID", right_on="PLAYER_ID", how="left")
    mh = m.dropna(subset=["HEIGHT_IN"]).copy()
    mh["HP"] = mh["HEIGHT_IN"] * mh["PARTIAL_POSS"]
    gh = mh.groupby("DEF_PLAYER_ID").agg(hp=("HP", "sum"), ph=("PARTIAL_POSS", "sum"))
    gh["guarded_height"] = gh["hp"] / gh["ph"]

    d = (m.groupby(["DEF_PLAYER_ID", "DEF_PLAYER_NAME"])
           .agg(poss=("PARTIAL_POSS", "sum"), excess=("EXCESS", "sum"))
           .reset_index())
    d["score_per100"] = 100 * d["excess"] / d["poss"]
    d = d.merge(gh[["guarded_height"]], on="DEF_PLAYER_ID", how="left")

    # role adjustment: remove the straight-line trend in guarded height
    ok = (d["poss"] >= MIN_POSS) & d["guarded_height"].notna()
    X = np.column_stack([np.ones(ok.sum()), d.loc[ok, "guarded_height"].values])
    y = d.loc[ok, "score_per100"].values
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    d["role_adj"] = np.nan
    d.loc[ok, "role_adj"] = y - X @ beta
    d["season"] = season

    print(f"{season}: {len(m):,} matchup rows, {ok.sum()} defenders with >= {MIN_POSS} "
          f"possessions, zero-sum check {zero_sum:+.3f} per 100")
    return d


# ---- Build all seasons --------------------------------------------------------
frames = {}
for s in SEASONS:
    try:
        frames[s] = season_scores(s)
    except Exception as e:
        print(f"Could not process {s}: {e}")
        print("  (if this was a download problem, wait a minute and run the script again)")

if len(frames) < 2:
    raise SystemExit("Need at least two seasons to compare.")


# ---- Year-over-year stability --------------------------------------------------
def stability(a, b, label):
    j = a.merge(b, on="DEF_PLAYER_ID", suffixes=("_a", "_b"))
    j = j.dropna(subset=["role_adj_a", "role_adj_b"])
    both2k = j[(j["poss_a"] >= 2000) & (j["poss_b"] >= 2000)]
    rows = []
    for tag, sub in [(f">= {MIN_POSS} poss both seasons", j),
                     (">= 2000 poss both seasons", both2k)]:
        for metric in ["score_per100", "role_adj", "guarded_height"]:
            rows.append({
                "subset": tag,
                "n": len(sub),
                "metric": metric,
                "pearson": sub[f"{metric}_a"].corr(sub[f"{metric}_b"]),
                "spearman": sub[f"{metric}_a"].rank().corr(sub[f"{metric}_b"].rank()),
            })
    print(f"\n=== {label} ===")
    print(pd.DataFrame(rows).round(2).to_string(index=False))


seasons_ok = [s for s in SEASONS if s in frames]
for a, b in zip(seasons_ok, seasons_ok[1:]):
    stability(frames[a], frames[b], f"{a} -> {b}")

# ---- Spot check across seasons --------------------------------------------------
allx = pd.concat(frames.values(), ignore_index=True)
spot = allx[allx["DEF_PLAYER_NAME"].isin(SPOT) & allx["role_adj"].notna()]
if len(spot):
    print("\nRole-adjusted score per 100 by season (negative = more suppression):")
    print(spot.pivot_table(index="DEF_PLAYER_NAME", columns="season",
                           values="role_adj").round(1).to_string())

allx.to_csv("yoy_scores_all_seasons.csv", index=False)
print("\nSaved yoy_scores_all_seasons.csv")