# NBA Defensive Metrics Project — Project Notes

## Project Goal

This project is being developed as a high-school data science/programming project for college applications.

The goal is to investigate how well NBA players defend, using NBA data to create and evaluate defensive metrics that may provide more meaningful information than simply looking at traditional defensive statistics.

The main research question we are exploring is:

> How much does a defender actually suppress an opponent's offensive performance when they are directly matched up against them?

The goal is NOT simply to create a list of defensive statistics. The project should focus on developing a reasonable methodology, explaining assumptions, accounting for sample size, testing the metrics, and determining what the data can and cannot tell us.

---

## Current Data

There are currently two major datasets.

### 1. Matchup Data

Source/API:

`nba_api.stats.endpoints.leagueseasonmatchups.LeagueSeasonMatchups`

Season:

`2022-23`

The matchup dataset contains direct offensive-player vs defensive-player matchup information.

The data includes information such as:

* offensive player ID
* offensive player name
* defensive player ID
* defensive player name
* games
* matchup minutes
* partial possessions
* matchup points
* field goals made/attempted
* field goal percentage
* three-pointers made/attempted
* three-point percentage
* additional matchup statistics

This is potentially the most important dataset because it gives direct matchup information rather than only overall player statistics.

---

### 2. Box/Advanced Player Stats

Source/API:

`nba_api.stats.endpoints.leaguedashplayerstats.LeagueDashPlayerStats`

Season:

`2022-23`

Measure type:

`Advanced`

The dataset includes player-level statistics such as:

* DEF_RATING
* E_DEF_RATING
* OFF_RATING
* NET_RATING
* TS_PCT
* USG_PCT
* PIE
* POSS
* FGM
* FGA
* FG_PCT
* and other advanced statistics

These statistics can be used as baseline defensive measurements and potentially to compare against the matchup-based metrics.

---

## Current Code

The current data-download code is:

```python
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
```

---

## Current Project Status

### Completed

* NBA API connection works.
* 2022-23 matchup data has been downloaded.
* 2022-23 advanced player data has been downloaded.
* Both datasets are saved as CSV files.
* Initial investigation of the matchup data has been completed.
* Initial investigation of the box/advanced statistics has been completed.

### Locked decisions

* **Minimum matchup sample:** `PARTIAL_POSS >= 20`.
* Why: 2022-23 median matchup is only 4.8 possessions. A 20-possession filter keeps 15,219 pairs (11.2% of rows) and 460 defenders. A 40-possession filter keeps only 3.1% of rows, which is too thin for a first pass.
* Later, still **weight by `PARTIAL_POSS`** so a 90-possession matchup counts more than a 20-possession one. Treat 40 as a sensitivity check, not the main cutoff.

### Not Completed Yet

The actual defensive metric/model has NOT been finalized.

Do not jump immediately into creating a large number of metrics.

The next step should be to systematically inspect the datasets and determine:

1. Exactly what each matchup column means.
2. Which matchup statistics can reliably be calculated.
3. Which existing NBA statistics should be used as baselines.
4. How to compare a player's matchup performance to their normal offensive performance.
5. How to handle very small matchup samples.
6. How to validate whether the resulting metrics are meaningful.
7. Whether multiple metrics should eventually be combined into an overall defensive score.

---

## Main Metric Idea

One promising direction is a concept similar to a:

### Matchup Suppression Score

The basic idea would be to compare how an offensive player normally performs with how that player performs when directly matched up against a particular defender.

For example, instead of simply asking:

> What is Player A's defensive rating?

we could ask:

> How much worse does Player B perform when Player A is defending them?

Possible components could include:

* matchup points per possession
* matchup FG%
* matchup 3P%
* scoring suppression
* turnover rate
* difference between expected and actual offensive performance

The exact formula has NOT been decided.

---

## Important Statistical Issue

Matchup sample size is extremely important.

A defender who has 40 possessions against an offensive player should not necessarily receive the same weight as a defender who has only 2 or 3 possessions against that player.

Very small matchup samples can produce extreme percentages that are not reliable.

The project should therefore investigate methods such as:

* minimum matchup possession thresholds
* weighting by matchup possessions
* aggregation across multiple opponents
* potentially shrinkage or other statistical techniques if appropriate

Do not treat every matchup row equally without investigating this issue.

---

## Possible Development Process

### Step 1 — Understand the data

Inspect:

* number of players
* number of matchup rows
* number of possessions
* distribution of matchup minutes
* distribution of matchup possessions
* missing values
* duplicate records
* very small samples

### Step 2 — Build basic matchup metrics

Examples:

* points per matchup possession
* matchup FG%
* matchup 3P%
* matchup scoring rate
* matchup turnover rate if the necessary field is available

### Step 3 — Establish player baselines

Use the box/advanced data and potentially additional offensive statistics to determine how an offensive player normally performs.

### Step 4 — Compare expected vs matchup performance

For example:

Normal performance:
Player B normally scores X points per possession.

Against Defender A:
Player B scores Y points per possession.

The difference could become one component of a defensive suppression metric.

### Step 5 — Handle sample size

Investigate how much confidence should be given to each matchup based on possessions/minutes.

### Step 6 — Validate

Compare the resulting metric against existing defensive statistics and/or known defensive players.

Do NOT simply assume the new metric is better because it produces interesting rankings.

### Step 7 — Build a final model

Only after the individual metrics have been investigated should an overall defensive score be considered.

---

## Important Project Philosophy

The goal is not to make a complicated-looking statistic.

The goal is to create a metric that:

* has a clear mathematical definition
* uses appropriate data
* accounts for sample size
* has understandable assumptions
* can be reproduced
* can be tested
* has limitations that are honestly discussed

The project should demonstrate data science and statistical reasoning rather than just programming ability.

---

## Next ChatGPT Session

When continuing this project, the first task should be:

1. Load both CSV files.
2. Inspect their exact columns and data types.
3. Determine what every relevant matchup column means.
4. Calculate basic descriptive statistics.
5. Determine reasonable minimum matchup sample sizes.
6. Brainstorm and mathematically define the first few defensive metrics.
7. Decide which metrics are redundant or unreliable.
8. Begin implementing the analysis in Python.

Do NOT immediately create a final defensive ranking.

The methodology should be developed first.
