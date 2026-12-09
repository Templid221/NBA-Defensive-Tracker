import os
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

SEASON = "2022-23"
CSV = f"matchups_{SEASON}.csv"

# Load the matchup data (from the CSV if it exists, otherwise from the NBA API)
if os.path.exists(CSV):
    m = pd.read_csv(CSV)
else:
    from nba_api.stats.endpoints import leagueseasonmatchups
    m = leagueseasonmatchups.LeagueSeasonMatchups(
        season=SEASON,
        season_type_playoffs="Regular Season",
        timeout=120,
    ).get_data_frames()[0]
    m.to_csv(CSV, index=False)

print("Rows loaded:", len(m))

# 1. Each offensive player's totals across ALL of his matchups
tot = (m.groupby("OFF_PLAYER_ID")[["PLAYER_PTS", "PARTIAL_POSS"]].sum()
         .rename(columns={"PLAYER_PTS": "T_PTS", "PARTIAL_POSS": "T_POSS"}))
m = m.merge(tot, on="OFF_PLAYER_ID")

# 2. Baseline that leaves out the current matchup (leave-one-out)
m["DEN"] = m["T_POSS"] - m["PARTIAL_POSS"]
m = m[m["DEN"] > 0].copy()
m["BASE_PPP"] = (m["T_PTS"] - m["PLAYER_PTS"]) / m["DEN"]
m["EXCESS"] = m["PLAYER_PTS"] - m["BASE_PPP"] * m["PARTIAL_POSS"]

# 3. Zero-sum check: this should be very close to 0
print("League-wide check (should be near 0):",
      m["EXCESS"].sum() / m["PARTIAL_POSS"].sum())

# 4. Defender scores, in points per 100 possessions
d = (m.groupby(["DEF_PLAYER_ID", "DEF_PLAYER_NAME"])
       .agg(poss=("PARTIAL_POSS", "sum"),
            excess=("EXCESS", "sum"),
            n_opp=("OFF_PLAYER_ID", "nunique"))
       .reset_index())
d["score_per100"] = 100 * d["excess"] / d["poss"]

# 5. Only defenders with real sample sizes
big = d[d["poss"] >= 1000].sort_values("score_per100")
print("\nMost suppression (lowest scores):")
print(big.head(10).to_string(index=False))
print("\nLeast suppression (highest scores):")
print(big.tail(10).to_string(index=False))

d.to_csv(f"defender_scores_v2_{SEASON}.csv", index=False)
print("\nSaved defender_scores_v2_2022-23.csv")