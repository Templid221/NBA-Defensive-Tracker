"""
Download 2022-23 NBA datasets used in this project.

1. Matchup data (who guarded whom)
2. Advanced player stats (DEF_RATING, TS_PCT, POSS, ...)
3. Traditional / Base player stats (PTS, FGA, TOV, ...) for offensive baselines

Existing CSVs are skipped so re-running is safe after a failed call.
Delete a CSV first if you want to re-download it.

Run: python3 nba_data_test.py
"""

from pathlib import Path

from nba_api.stats.endpoints import leagueseasonmatchups, leaguedashplayerstats
import pandas as pd
import time

SEASON = "2022-23"
SLEEP_SECONDS = 2


def save_if_missing(path, pull_fn):
    path = Path(path)
    if path.exists():
        print(f"Already have {path.name}, skipping download.\n")
        return pd.read_csv(path)

    print(f"Pulling {path.name}...")
    df = pull_fn()
    df.to_csv(path, index=False)
    print(f"Got {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Saved to {path.name}\n")
    time.sleep(SLEEP_SECONDS)
    return df


def pull_matchups():
    matchups = leagueseasonmatchups.LeagueSeasonMatchups(
        season=SEASON,
        season_type_playoffs="Regular Season",
    )
    return matchups.get_data_frames()[0]


def pull_player_stats(measure_type):
    stats = leaguedashplayerstats.LeagueDashPlayerStats(
        season=SEASON,
        season_type_all_star="Regular Season",
        measure_type_detailed_defense=measure_type,
    )
    return stats.get_data_frames()[0]


if __name__ == "__main__":
    matchup_df = save_if_missing(f"matchups_{SEASON}.csv", pull_matchups)
    print("Matchup columns:", matchup_df.columns.tolist())
    print(matchup_df.head(), "\n")

    box_df = save_if_missing(
        f"boxstats_{SEASON}.csv",
        lambda: pull_player_stats("Advanced"),
    )
    preview_cols = [c for c in ["PLAYER_NAME", "DEF_RATING"] if c in box_df.columns]
    print(box_df[preview_cols].head(10), "\n")

    trad_df = save_if_missing(
        f"tradstats_{SEASON}.csv",
        lambda: pull_player_stats("Base"),
    )
    preview_cols = [
        c
        for c in ["PLAYER_NAME", "PTS", "FGA", "FG3A", "FTA", "TOV", "MIN"]
        if c in trad_df.columns
    ]
    print(trad_df[preview_cols].head(10), "\n")

    print("Done.")
