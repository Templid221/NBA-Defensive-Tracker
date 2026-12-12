# NBA Defensive Metrics Project

A high-school data science project that tests whether NBA matchup data can measure how much a defender suppresses the player he is guarding. The focus is the methodology: clear definitions, honest handling of sample size, and testing whether a metric is valid before trusting its rankings.

**Research question:** How much does a defender actually suppress an opponent's offensive performance when directly matched up against him?

The goal is not a list of defensive statistics. It is to develop a reasonable method, state its assumptions, account for sample size, test the metric several ways, and say what the data can and cannot tell us.

---

## Summary of findings

I built a **Matchup Suppression Score** (opponents' points over expected, per 100 matchup possessions) and tested it in five steps. The short version:

1. **A diagnostic caught a bug.** The first version's scores averaged about -4 per 100 possessions when they should average 0. Rebuilding the baseline from the matchup data fixed it.
2. **The scores mostly reflect who a defender is assigned to guard.** The traits of a defender's opponents (height, usage, assist rate, rebound rate) explain 52-60% of the variance in his score. Guards and wings look good, bigs look bad, and well-regarded rim protectors such as Brook Lopez rank near the bottom.
3. **The scores are not noise.** Reliability is 0.78-0.81, and role-adjusted scores correlate 0.70-0.77 from one season to the next. Most of that persistence stays with the player when he changes teams.
4. **They do not agree with an independent benchmark.** Compared with team-adjusted on-court DEF_RATING, the correlation was 0.14, -0.08, and 0.00 across three seasons. The two measures treat role in opposite ways and disagree most on rim protectors.
5. **Conclusion.** As defined, the score is a reliable and stable measure of how a defender fares in his *assigned matchups*, but it is not a valid measure of overall defensive quality. The most likely reason is that matchup data credits only the assigned defender and does not credit help defense, such as contesting or blocking shots against other players. That explanation has not been directly tested: the one place the matchup data might have measured help defense, its `HELP_*` columns, turned out to be empty for 2022-23.

---

## Data

All data come from the NBA Stats API through `nba_api`, for the regular seasons 2021-22, 2022-23, and 2023-24. The 2022-23 season is the main focus.

### 1. Matchup data

`nba_api.stats.endpoints.leagueseasonmatchups.LeagueSeasonMatchups`

2022-23 has 135,389 rows and 27 columns (2021-22: 142,455 rows; 2023-24: 137,762). Each row is one offensive player vs. one defender. Key columns:

| Column | Meaning |
| --- | --- |
| `OFF_PLAYER_ID`, `OFF_PLAYER_NAME` | The player being guarded |
| `DEF_PLAYER_ID`, `DEF_PLAYER_NAME` | The assigned defender |
| `GP`, `MATCHUP_MIN`, `MATCHUP_TIME_SEC` | Games and time of the matchup |
| `PARTIAL_POSS` | Matchup possessions (the sample-size unit) |
| `PLAYER_PTS` | Points scored by the offensive player in the matchup |
| `TEAM_PTS` | Team points while the matchup was on (mixes in teammates, so not used) |
| `MATCHUP_FGM/FGA`, `MATCHUP_FG3M/FG3A`, `MATCHUP_FTM/FTA` | Shooting in the matchup |
| `MATCHUP_AST`, `MATCHUP_TOV`, `MATCHUP_BLK` | Other matchup events |
| `HELP_BLK`, `HELP_FGM`, `HELP_FGA`, `HELP_FG_PERC` | Help-defense columns (all zero in 2022-23, so unusable; see Step 6) |

### 2. Player bio and box-score stats

* **Bio stats** (`LeagueDashPlayerBioStats`): height, team, usage rate, assist rate, rebound rates. Used to describe the players each defender guards.
* **Advanced stats** (`LeagueDashPlayerStats`, measure type Advanced): `DEF_RATING` and related ratings. Used for validation only.

Notes on `DEF_RATING`: it is the team's defensive rating while the player is on the court, so it mixes in teammates and scheme. I compared against a **team-adjusted** version (player rating minus his team's minutes-weighted average), used only players who stayed with one team all season, and required at least 1,000 on-court possessions. Joins are always on `PLAYER_ID`, never on names.

---

## Metric definition: Matchup Suppression Score

For offensive player *i* guarded by defender *j*, the expected scoring rate is player *i*'s points per possession against **all other defenders** (leave-one-out):

$$
b_{ij} = \frac{\sum_k \text{PTS}_{ik} - \text{PTS}_{ij}}{\sum_k \text{POSS}_{ik} - \text{POSS}_{ij}}
$$

The matchup's excess points are the actual points minus the expected points:

$$
\text{excess}_{ij} = \text{PTS}_{ij} - b_{ij}\cdot\text{POSS}_{ij}
$$

A defender's score is his total excess points per 100 matchup possessions. Summing before dividing weights each matchup by its possessions:

$$
S_j = 100 \cdot \frac{\sum_i \text{excess}_{ij}}{\sum_i \text{POSS}_{ij}}
$$

A **negative** score means opponents scored less than expected against him. Defenders with fewer than 1,000 total matchup possessions are excluded from all results below.

**Why leave-one-out:** if a defender's own matchup helped set the baseline, it would be partly compared against itself.

**Zero-sum check:** every point is charged to exactly one defender, so the possession-weighted average score across the league should be about 0.

**Role-adjusted score:** the score minus the part explained by a straight-line trend in the average height of the players the defender guards (possession-weighted). This is "Model A" below.

---

## Methodology log

### Step 1: the baseline bug

The first version used each offensive player's season points per possession from box-score data as the baseline. Defender scores then centered around about -0.04 points per possession (roughly -4 per 100), when the zero-sum check says they should center on 0. That meant nearly every defender looked like he suppressed scoring, which is impossible. The likely cause is that the two rates were measured on different possession definitions. Rebuilding the baseline from the matchup data fixed it:

| Version | League-wide check |
| --- | --- |
| Season box-score baseline | about -4 per 100 possessions |
| Matchup-derived leave-one-out baseline | about -0.03 per 100 (all three seasons) |

### Step 2: the scores sort by defender role

With the offset fixed, the scores still split by position (2022-23, defenders with at least 1,000 possessions):

| Lowest scores (most "suppression") | Score per 100 | Highest scores (least "suppression") | Score per 100 |
| --- | --- | --- | --- |
| Eric Gordon | -9.97 | Luke Kornet | +15.65 |
| Gordon Hayward | -8.98 | Brook Lopez | +13.36 |
| OG Anunoby | -8.78 | Zach Collins | +12.83 |
| Jevon Carter | -8.16 | Paul Reed | +12.43 |
| Jimmy Butler | -8.03 | Walker Kessler | +11.61 |

The spread (about 10 points per 100 either way) is far larger than sampling noise should produce, so I tested what was driving it.

**Rebound rate (rough proxy for being a big).** Across 368 defenders the correlation between score and rebound rate was 0.64 (about 41% of the variance). Average score rose from -2.2 per 100 in the lowest rebound-rate quartile to +5.3 in the highest. Subtracting group averages was too crude: the top quartile mixes centers with high-rebounding forwards, and Brook Lopez fell just below the cutoff and was not adjusted.

**Listed height.** The correlation was 0.58 (34% of the variance), and each extra inch was worth about 0.9 points per 100. Average score by height group: 6'4" and under -2.0, 6'5"-6'7" -1.8, 6'8"-6'10" +2.5, 6'11" and up +6.6. Ranking within height groups did not fix the problem, because height cannot distinguish a 6'9" wing from a 6'9" center.

**Height of the players he guards.** For each defender I computed the possession-weighted average height of his opponents. This explained 44% of the variance (more than his own height, 34%, and adding his own height gave no gain). Each extra inch of average opponent height was worth about 2.4 points per 100. This is the role adjustment used in the rest of the project. It moved several perimeter defenders up (Herbert Jones 36th, Marcus Smart 38th, Jrue Holiday 63rd of 368) but left rim protectors at the bottom (Brook Lopez 365th, Evan Mobley 269th, Rudy Gobert 224th).

**Richer controls (Model B).** Adding the average usage rate, assist rate, and defensive rebound rate of the players guarded raised the variance explained to 52-60% (adjusted R squared; height alone: 34-44%). The effect was driven mainly by rebound rate (positive every year), and usage was consistently negative, which may reflect stars being assigned to the best defenders. Model B was **not adopted**: it improved some rankings and worsened others, and the year-over-year correlation fell from 0.70/0.77 to 0.65/0.67.

| Defender (2022-23, rank of 368) | Raw | Opponent height (A) | Four opponent traits (B) |
| --- | --- | --- | --- |
| Brook Lopez | 367 | 365 | 359 |
| Evan Mobley | 323 | 269 | 336 |
| Rudy Gobert | 329 | 224 | 165 |
| Jaren Jackson Jr. | 298 | 214 | 127 |
| Bam Adebayo | 178 | 19 | 3 |
| Alex Caruso | 190 | 244 | 351 |
| Herbert Jones | 33 | 36 | 197 |
| Mikal Bridges | 23 | 61 | 90 |
| Eric Gordon | 1 | 3 | 7 |

### Step 3: sampling noise and shrinkage

Bootstrap standard errors came from resampling each defender's matchup rows (his opponents) 1,000 times. Shrinkage is empirical Bayes: each score is pulled toward the league average in proportion to its noise.

| Season | Defenders | SD of scores | Typical standard error | Reliability | Clearly different from average (shrunk) |
| --- | --- | --- | --- | --- | --- |
| 2021-22 | 375 | 3.59 | 1.68 | 0.78 | 32.8% |
| 2022-23 | 368 | 3.59 | 1.67 | 0.78 | 34.5% |
| 2023-24 | 361 | 3.86 | 1.70 | 0.81 | 36.6% |

*Reliability is the share of the variance in scores that is not sampling noise.* The observed year-over-year correlations (0.70 and 0.77) were close to the ceiling that noise alone allows (0.78 and 0.79), so true scores were stable across seasons. Shrinkage mostly changes defenders with fewer possessions (Luke Kornet falls from +11.9 to +6.7). Persistent oddities such as Brook Lopez (+5.1 after shrinkage; 95% interval +1.6 to +8.5) cannot be explained by noise.

### Step 4: stability across seasons and team changes

Role-adjusted scores correlated 0.70 (2021-22 to 2022-23, 290 defenders) and 0.77 (2022-23 to 2023-24, 293 defenders), compared with 0.84-0.85 for raw scores. The average height of opponents guarded was far more stable (0.96-0.98), so raw stability partly reflects stable roles.

For defenders who changed teams, the correlation was lower but still substantial:

| Seasons | Stayed on same team | Changed teams | Gap (95% range) |
| --- | --- | --- | --- |
| 2021-22 to 2022-23 | 0.74 (n=204) | 0.63 (n=86) | 0.11 (-0.02 to 0.27) |
| 2022-23 to 2023-24 | 0.81 (n=202) | 0.69 (n=91) | 0.12 (0.01 to 0.26) |
| Pooled | 0.78 (n=406) | 0.65 (n=177) | 0.12 (0.03 to 0.22) |

Team context contributes some of the score, but most of the persistence travels with the player. This test cannot separate defensive skill from persistent role or style effects. The team listed is the player's team at the end of each season, so mid-season trades can be misclassified, and the pooled range is slightly too narrow because some defenders appear twice.

### Step 5: validation against team-adjusted DEF_RATING

| Season | Defenders | Matchup score vs. team-adjusted DEF_RATING (correlation) |
| --- | --- | --- |
| 2021-22 | 322 | 0.14 |
| 2022-23 | 319 | -0.06 |
| 2023-24 | 307 | 0.00 |

(Role-adjusted scores; both measures treat lower as better, so agreement would show up as a positive correlation. The 95% range included zero in two of the three seasons, and raw and shrunk versions gave the same picture.)

* **Not explained by noise in DEF_RATING alone.** Team-adjusted DEF_RATING was much less stable (year-over-year 0.27-0.31) than the matchup score (0.72-0.79), but that cannot account for agreement near zero.
* **The two measures treat role oppositely.** The matchup score correlated 0.60-0.66 with the height of the players guarded, while DEF_RATING correlated about 0 (-0.05 to 0.05).
* **They disagree most on rim protectors.**

| Defender (2022-23, rank of 319) | Matchup score rank | DEF_RATING rank |
| --- | --- | --- |
| Brook Lopez | 316 | 44 |
| Jaren Jackson Jr. | 184 | 54 |
| Rudy Gobert | 192 | 94 |
| Alex Caruso | 212 | 28 |
| OG Anunoby | 1 | 111 |
| Gordon Hayward | 2 | 93 |
| Herbert Jones | 31 | 203 |
| Marcus Smart | 32 | 277 |

---

### Step 6: attempt to test the help-defense explanation (dead end)

The matchup data includes four help-defense columns (`HELP_BLK`, `HELP_FGM`, `HELP_FGA`, `HELP_FG_PERC`). I planned to inspect what they record and, if usable, add help-defense credit to the score and re-test it against DEF_RATING.

**Result: the columns are empty.** For 2022-23, all four are zero in every one of the 135,389 matchup rows, so they carry no information and the planned test could not be run. I inspected 2022-23 only.

By contrast, the ordinary matchup blocks column (`MATCHUP_BLK`) is populated. Across the 368 defenders with at least 1,000 possessions, blocks per 100 matchup possessions correlated +0.52 with the matchup score and +0.55 with the defender's height. This fits the role pattern found earlier (bigs block more shots and have worse matchup scores), but it says nothing about help defense, because it counts only blocks in the defender's own assigned matchups.

The help-defense explanation therefore remains a hypothesis.

---

## Conclusions

* The Matchup Suppression Score, as defined, is a **reliable and stable** measure (low sampling noise, persistent across seasons, mostly persistent across team changes).
* It is **dominated by assignment structure**: who a defender is matched against explains most of the variation between defenders.
* It **does not agree** with an independent measure of defensive impact, and the disagreement is largest for rim protectors.
* Therefore it should not be read as a measure of overall defensive quality or used as a league-wide ranking. It describes how well a defender holds the specific players he is assigned.
* The most likely reason is that matchup data credits only the assigned defender and gives no credit for help defense. This is a hypothesis, not a result, and the matchup data's own help-defense columns are empty, so it could not be tested with this dataset.

---

## Limitations

* The metric measures how well a defender holds his **assigned player**, not his total defensive impact.
* Assignment-based matchup data cannot see help defense, rim protection of other players' shots, or switching context. The `HELP_*` columns that might have captured some of this were all zero in 2022-23.
* Defenders are not assigned randomly: good defenders may draw harder assignments, and teammates and scheme influence every result. Controlling for the opponent mix may therefore remove some real defensive signal along with the role effect.
* Team-adjusted DEF_RATING is itself an imperfect benchmark (it includes teammates and context). The validation result says the two measures do not track each other, not which one is wrong. The role and rim-protector evidence is what points to the matchup score.
* Height and rebound rate are crude stand-ins for position. Real position data was not used.
* The 20- and 40-possession row-level cutoffs originally planned as sensitivity checks were not run. The baseline uses all rows, and the cutoff is applied at the defender level (1,000 possessions).
* Three seasons of data, and the analysis centers on 2022-23.

---

## Possible next steps

1. **Test the help-defense explanation with a different source.** The `HELP_*` columns were empty, so one option is the NBA's shot-defense tracking data (shots each defender contests, for example at the rim). The test would be whether rim protectors who rate well on contested shots still have poor matchup scores, which would be direct evidence that matchup scores miss rim protection. Also check whether the `HELP_*` columns are populated in other seasons.
2. Use real position data instead of height and rebound rate.
3. Run the row-level cutoff sensitivity checks (20 and 40 possessions).
4. Compare against additional benchmarks and more seasons.

---

## Reproducing the results

### Project layout

```
NBA Defensive Prediction/
├── PROJECT_NOTES.md
├── requirements.txt
├── scripts/       numbered analysis scripts (run in order)
├── notebooks/     early data exploration notebook
├── data/          downloaded data and generated result files
├── figures/       images and the spot-check table
└── archive/       early work kept for reference
```

### Running the scripts

Install the requirements (`pip install -r requirements.txt`), then run the scripts in the order below **from the `data` folder**, because they read and write their CSV files in the current folder:

```
cd data
python3 ../scripts/02_defender_scores.py
```

Raw downloads (matchups, bio stats, box stats) are cached as CSV files after the first download and are not stored in the repository, so a fresh copy downloads them again on the first run. Figures are written to the `figures` folder at the project root. `v1_biased_scores_2022-23.csv` is the output of the first, biased version of the metric, kept only for the before/after figure.


| Order | Script | What it does |
| --- | --- | --- |
| 1 | `01_download_data.py` | Downloads the 2022-23 matchup and box-score data |
| 2 | `02_defender_scores.py` | Builds the matchup suppression scores (writes `defender_scores_v2_2022-23.csv`) |
| 3 | `03_position_check.py` | Tests the link between score and rebound rate |
| 4 | `04_position_groups.py` | Downloads heights; compares scores across height groups |
| 5 | `05_role_adjust.py` | Computes opponent-height role adjustment |
| 6 | `06_year_over_year.py` | Builds scores for three seasons; year-over-year stability |
| 7 | `07_team_change_test.py` | Stayers vs. players who changed teams |
| 8 | `08_rich_role_controls.py` | Adds opponent usage, assist, and rebound controls (Model B) |
| 9 | `09_bootstrap_shrinkage.py` | Bootstrap standard errors, shrinkage, reliability |
| 10 | `10_def_rating_check.py` | Comparison with team-adjusted DEF_RATING |
| 11 | `11_make_figures.py` | Produces the figures and the spot-check table |
| 12 | `12_inspect_help_columns.py` | Inspects the `HELP_*` columns (found them empty in 2022-23) |

The figures are: the baseline fix, score vs. opponent height, variance explained, year-over-year stability, noise vs. possessions, agreement with DEF_RATING, and stayers vs. movers.

<details>
<summary>Original data-download script</summary>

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

</details>

---

## Project philosophy

The goal is not a complicated-looking statistic. The goal is a metric, and a way of testing it, that:

* has a clear mathematical definition
* uses appropriate data
* accounts for sample size
* has understandable assumptions
* can be reproduced
* can be tested
* has limitations that are honestly discussed

The project is meant to show statistical reasoning, including being willing to report that a first idea did not work and why.