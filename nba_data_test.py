"""
Step 1: Test that nba_api works and pull one season of data.

Run this with: python3 nba_data_test.py

This pulls:
1. Matchup data (who guarded whom, how many points they gave up) for the 2022-23 season
2. Box-score defensive stats (DEF_RATING etc.) for the same season

If this works, you'll see two CSV files appear in the same folder as this script.
"""

from nba_api.stats.endpoints import leagueseasonmatchups, leaguedashplayerstats
import pandas as pd
import time

SEASON = '2022-23'

print(f"Pulling matchup data for {SEASON}...")
matchups = leagueseasonmatchups.LeagueSeasonMatchups(
    season=SEASON,
    season_type_playoffs='Regular Season'
)
matchup_df = matchups.get_data_frames()[0]

print(f"Got {matchup_df.shape[0]} rows, {matchup_df.shape[1]} columns")
print("Columns:", matchup_df.columns.tolist())
print(matchup_df.head())

matchup_df.to_csv(f'matchups_{SEASON}.csv', index=False)
print(f"Saved to matchups_{SEASON}.csv\n")

# Be polite to the API before the next call
time.sleep(2)

print(f"Pulling box-score defensive stats for {SEASON}...")
box_stats = leaguedashplayerstats.LeagueDashPlayerStats(
    season=SEASON,
    season_type_all_star='Regular Season',
    measure_type_detailed_defense='Advanced'
)
box_df = box_stats.get_data_frames()[0]

print(f"Got {box_df.shape[0]} rows, {box_df.shape[1]} columns")
print(box_df[['PLAYER_NAME', 'DEF_RATING']].head(10))

box_df.to_csv(f'boxstats_{SEASON}.csv', index=False)
print(f"Saved to boxstats_{SEASON}.csv\n")

print("Done! Check the two CSV files that were created.")
