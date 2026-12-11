NBA Defensive Metrics Project

A high-school data science project that tests whether NBA matchup data can measure how much a defender suppresses the player he is guarding. The focus is the methodology: clear definitions, honest handling of sample size, and testing whether a metric is valid before trusting its rankings.

Research question: How much does a defender actually suppress an opponent's offensive performance when directly matched up against him?

This is not meant to produce a list of defensive statistics. It is meant to develop a reasonable method, explain its assumptions, account for sample size, test the metric, and say what the data can and cannot tell us.

Status: Iteration 1 of the metric is built and diagnosed (scores track defender role; rebound rate alone explains about 41% of the variance). It is not yet valid as a defender ranking. See the Methodology log.

Data

Both datasets are pulled from the NBA Stats API through nba_api, for the 2022-23 regular season.

1. Matchup data

nba_api.stats.endpoints.leagueseasonmatchups.LeagueSeasonMatchups

135,389 rows and 27 columns. Each row is one offensive player vs. one defender. Key columns:

Column	Meaning
OFF_PLAYER_ID, OFF_PLAYER_NAME	The player being guarded
DEF_PLAYER_ID, DEF_PLAYER_NAME	The assigned defender
GP, MATCHUP_MIN, MATCHUP_TIME_SEC	Games and time of the matchup
PARTIAL_POSS	Matchup possessions (the sample-size unit)
PLAYER_PTS	Points scored by the offensive player in the matchup
TEAM_PTS	Team points while the matchup was on (mixes in teammates, so not used)
MATCHUP_FGM/FGA, MATCHUP_FG3M/FG3A, MATCHUP_FTM/FTA	Shooting in the matchup
MATCHUP_AST, MATCHUP_TOV, MATCHUP_BLK	Other matchup events
HELP_BLK, HELP_FGM, HELP_FGA, HELP_FG_PERC	Help-defense columns (not yet investigated)

This is the most important dataset because it gives direct matchup information.

2. Box / advanced player stats

nba_api.stats.endpoints.leaguedashplayerstats.LeagueDashPlayerStats (measure type: Advanced)

Used for validation, not for baselines. Notes on this file:

DEF_RATING is the team's defensive rating while the player is on the court, so it mixes in teammates and scheme. Compare against a team-adjusted version (player rating minus his team's minutes-weighted average) before drawing conclusions.
Very small samples are meaningless (some rows have fewer than 10 possessions). Require a minimum such as POSS >= 500.
Join on PLAYER_ID, never on names.
Code
Data download: pulls both datasets and saves matchups_2022-23.csv and boxstats_2022-23.csv.
scores_v3.py: builds the matchup-based defender scores (the Iteration 1 metric) and saves defender_scores_v2_2022-23.csv.
position_check.py: tests whether the scores track defender role (see Iteration 1).

Download script:

python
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
box_stats = leaguedashpglayerstats.LeagueDashPlayerStats(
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
Metric definition (Iteration 1: Matchup Suppression Score)

For offensive player i guarded by defender j, the expected scoring rate is player i's points per possession against all other defenders (leave-one-out):

$$b_{ij} = \frac{\sum_k \text{PTS}_{ik} - \text{PTS}_{ij}}{\sum_k \text{POSS}_{ik} - \text{POSS}_{ij}}$$

The matchup's excess points are the actual points minus the expected points:

$$\text{excess}_{ij} = \text{PTS}_{ij} - b_{ij}\cdot\text{POSS}_{ij}$$

A defender's score is his total excess points per 100 matchup possessions. Summing before dividing automatically weights each matchup by its possessions:

$$S_j = 100 \cdot \frac{\sum_i \text{excess}_{ij}}{\sum_i \text{POSS}_{ij}}$$

A negative score means opponents scored less than expected against him. Players with fewer than 1,000 total matchup possessions are excluded from the tables below.

Why leave-one-out: if a defender's own matchup helped set the baseline, it would be partly compared against itself.

Zero-sum check: every point is charged to exactly one defender, so the possession-weighted average score across the league should be about 0. This check caught a bug in the first attempt (below).

Methodology log
Iteration 1: naive matchup suppression score (result: not valid as a defender ranking)

Problem 1: baseline mismatch (found and fixed). The first version used each offensive player's season points per possession from box-score data as the baseline. The defender scores then centered around about -0.04 points per possession (roughly -4 per 100), when the zero-sum check says they should center on 0. That means nearly every defender looked like he suppressed scoring, which is impossible. The likely cause is that the two rates were measured on different possession definitions. Rebuilding the baseline from the matchup data itself (the definition above) fixed the offset:

Version	League-wide check (points per possession)
Season box-score baseline	about -0.04
Matchup-derived leave-one-out baseline	-0.0003 (about -0.03 per 100)

Problem 2: scores sort by defender role (open). With the offset fixed, the scores still split by position. Defenders with at least 1,000 possessions:

Lowest scores (most "suppression")	Score per 100	Highest scores (least "suppression")	Score per 100
Eric Gordon	-9.97	Luke Kornet	+15.65
Gordon Hayward	-8.98	Brook Lopez	+13.36
OG Anunoby	-8.78	Zach Collins	+12.83
Jevon Carter	-8.16	Paul Reed	+12.43
Jimmy Butler	-8.03	Walker Kessler	+11.61

The lowest 10 are all guards and wings and the highest 10 are all bigs, including Brook Lopez, a highly regarded rim protector that season. The metric fails the sanity check "does this separate good defenders from bad ones?"

The spread (about ±10 per 100) is also far larger than sampling noise should produce. A rough back-of-envelope estimate puts the pure noise at only a point or two per 100 over about 4,000 possessions, so the pattern is systematic. A proper bootstrap standard error will replace this estimate.

Current interpretation (hypothesis, supported by a first test). The matchup table credits only the assigned defender for points scored by the player he is guarding. Two things follow:

Help defense is invisible. A rim protector's value comes largely from contesting and blocking other players' shots, which is never attributed to him.
Different defender types face different possessions. Bigs are often the nominal defender when a guard comes off a screen, so the possessions they are charged with are not comparable to those a wing is charged with.

Test of the hypothesis: position_check.py measures how strongly the score tracks rebound rate (a rough stand-in for being a big), averages the score by rebound-rate group, and compares each defender only to others in his group.

Result: Across 368 defenders with at least 1,000 matchup possessions, the correlation between score and rebound rate was 0.64 (about 41% of the variance). The average score rose from -2.2 per 100 in the lowest rebound-rate quartile to +5.3 in the highest. This supports the hypothesis that the scores mostly reflect defender role. 
Height check: Across the 368 defenders with at least 1,000 possessions, score correlated 0.58 with listed height (r² = 0.34), a weaker proxy than rebound rate (0.64). Average score rose from −2.0 per 100 for players 6'4" and under to +6.6 for 6'11" and up. Ranking defenders within height groups did not fix the problem: forwards (Tatum, LeBron James, Jerami Grant) ranked best and centers and big forwards (Drew Eubanks, Paul Reed, Dwight Powell) ranked worst, because the 6'8"–6'10" group mixes both types. Height is therefore a poor stand-in for role. The remaining pattern appears to reflect the type of possessions each defender is assigned, not his skill.
Role adjustment: For each defender, I computed the possession-weighted average height of the players he guarded. This explained 44% of the variance in score, compared with 34% for his own height (adding own height gave no further gain). Removing the guarded-height trend improved several perimeter defenders' rankings (Herbert Jones 36th, Marcus Smart 38th, Jrue Holiday 63rd of 368) but left rim protectors at the bottom (Brook Lopez 365th, Evan Mobley 269th, Rudy Gobert 224th). One possible explanation is that matchup data credits a wing for shots contested by the rim protector behind him and charges the big for the points scored against him. This is a hypothesis and has not been tested. 
Year-over-year stability: Role-adjusted scores correlated 0.70–0.80 between consecutive seasons (2021-22 → 2022-23, 2022-23 → 2023-24; 290–293 defenders with at least 1,000 possessions in both), versus 0.84–0.87 for raw scores. The average height of opponents guarded was far more stable (0.96–0.98). The metric therefore captures something persistent, but persistence alone doesn't show it measures defensive skill: role, assignment patterns, and team context are all stable. Questionable results also persist across seasons (Eric Gordon near the top, Brook Lopez and Evan Mobley near the bottom). Next: test whether scores persist for defenders who change teams.
Team-change test: Role-adjusted scores correlated 0.74 and 0.81 between consecutive seasons for defenders who stayed on the same team, and 0.63 and 0.69 for those who changed teams (pooled: 0.78 vs. 0.65; gap 0.12, 95% range 0.03 to 0.22). The gap suggests team context contributes some of the score, but most of the persistence travels with the player. This doesn't separate defensive skill from persistent role or style effects not captured by opponent height, which remain the leading explanation for implausible results such as Eric Gordon ranking near the top and Brook Lopez near the bottom. Team is recorded at season end, so players traded mid-season may be misclassified.
Richer role controls: I added three more opponent traits to the role adjustment: the average usage rate, assist rate, and defensive rebound rate of the players each defender guards. Together with height they explained 52–60% of the variance in defender scores (vs. 34–44% for height alone), so most of the variation reflects assignment. The effect was driven mainly by rebound rate, and usage was consistently negative, which may reflect stars being assigned to the best defenders. The adjusted score still persisted across seasons (0.65–0.67) but less than the raw score (0.84–0.85). Rankings improved for some rim protectors (Jaren Jackson Jr., Rudy Gobert) and worsened for some perimeter defenders (Alex Caruso, Herbert Jones, Mikal Bridges), so Model B is not clearly better. Conclusion: matchup data alone cannot separate defensive skill from assignment effects.
Noise and shrinkage: Bootstrap standard errors (1,000 resamples of each defender's opponents) averaged about 1.7 points per 100 possessions, against a spread of about 3.6 in role-adjusted scores, giving a reliability of 0.78–0.81. Observed year-over-year correlations (0.70 and 0.77) were close to the ceiling imposed by sampling noise alone (0.78 and 0.79), so true scores were stable across seasons. After empirical-Bayes shrinkage, only 33–37% of defenders had a 95% interval that excluded the league average. Persistent oddities, such as Brook Lopez's score (+5.1 shrunk; interval +1.6 to +8.5), cannot be explained by noise. They are consistent with matchup data crediting assignment structure and not help defense, but this has not been directly tested.
Comparison with DEF_RATING: I compared role-adjusted matchup scores with team-adjusted on-court DEF_RATING (player rating minus his team's minutes-weighted average; players with a single team and at least 1,000 possessions; 307–322 defenders per season). The correlations were 0.14, −0.08, and 0.00 across the three seasons, and the 95% range included zero in two of them. Team-adjusted DEF_RATING was much less stable year to year (0.27–0.31) than the matchup score (0.72–0.79), but that alone cannot explain the lack of agreement. The matchup score correlated strongly with the height of the players guarded (0.60–0.66) while DEF_RATING did not (about 0). The measures disagreed most on rim protectors (e.g., Brook Lopez ranked 316th of 319 on the matchup score and 44th on DEF_RATING). Conclusion: the matchup suppression score is reliable and stable but does not agree with an independent measure of defensive impact, so it should not be interpreted as a measure of defensive quality.

I finished up on the figures to show correlation with defender height and matchup suppression score, the difference in my first and last metric, the share in variance of a defender's score based on the height of the guarded player, the yearly change in score, and how the scores mainly follow a player's performance rather than the team's.

The rough within-group comparison was too crude to use: the top quartile mixes centers with high-rebounding forwards, so forwards such as Tatum, LeBron James, and Aaron Gordon looked elite only because the group average was inflated by centers. Brook Lopez, a low-rebounding center, fell just below the top-quartile cutoff and was not adjusted at all. Rebound rate is a poor proxy for position, so the next version needs real position or height data.

Decisions
Locked
Baseline: built from the matchup data itself, leaving out the current matchup. Box-score stats are not used for baselines.
Weighting: matchups are weighted by PARTIAL_POSS (achieved by summing excess points before dividing).
Revised
Minimum sample: the original plan filtered matchup rows at PARTIAL_POSS >= 20 (median matchup is only 4.8 possessions; this keeps 15,219 pairs, or 11.2% of rows, and 460 defenders). Iteration 1 instead builds the baseline from all rows, so the baseline is not computed from a filtered sample, and applies a minimum at the defender level (1,000 total possessions for the tables). The 20- and 40-possession row cutoffs become sensitivity checks.
Sample size

Matchup sample size is extremely important. A defender with 40 possessions against a player should not count the same as one with 2 or 3, and tiny samples produce extreme percentages. Plan:

possession weighting (done)
a minimum total-possession cutoff for reporting defenders (done, 1,000)
shrinkage toward zero for defenders with fewer possessions, for example shrunk = raw * n / (n + k), with k estimated from the ratio of noise variance to true-talent variance
bootstrap standard errors for each defender score
Validation plan

Do not assume a metric is better because it produces interesting rankings.

Face validity: do known elite defenders and rim protectors land in sensible places? (Currently failing.)
Year-over-year stability: pull 2021-22 and 2023-24 and check whether a defender's score in one season predicts the next. If it does not, the score is mostly noise.
Comparison with team-adjusted DEF_RATING: expect a modest positive relationship, not a perfect one.
Sensitivity: rerun with different cutoffs and see how much rankings move.
Next steps
Compare defenders within position groups, using real position or height data (for example from the NBA API bio-stats endpoint) instead of rebound rate.
Investigate the HELP_* columns, which may capture some of the help defense the main columns miss.
Add shrinkage and bootstrap standard errors.
Run the year-over-year and team-adjusted DEF_RATING validation.
Only then consider combining components (scoring, FG%, 3P%, turnovers) into one defensive score.
Limitations
The metric measures how well a defender holds his assigned player, not his total defensive impact.
Assignment-based matchup data cannot see help defense, rim protection, or switching context.
Defenders are not assigned randomly: good defenders may draw harder assignments, and teammates and scheme influence every result.
One season of data is a small sample for a defender-level metric.
Project philosophy

The goal is not a complicated-looking statistic. The goal is a metric that:

has a clear mathematical definition
uses appropriate data
accounts for sample size
has understandable assumptions
can be reproduced
can be tested
has limitations that are honestly discussed

The project should demonstrate data science and statistical reasoning, not just programming ability.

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
5. **Conclusion.** As defined, the score is a reliable and stable measure of how a defender fares in his *assigned matchups*, but it is not a valid measure of overall defensive quality. The most likely reason is that matchup data credits only the assigned defender and does not credit help defense, such as contesting or blocking shots against other players. That explanation has not been directly tested.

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
| `HELP_BLK`, `HELP_FGM`, `HELP_FGA`, `HELP_FG_PERC` | Help-defense columns (not yet investigated) |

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

## Conclusions

* The Matchup Suppression Score, as defined, is a **reliable and stable** measure (low sampling noise, persistent across seasons, mostly persistent across team changes).
* It is **dominated by assignment structure**: who a defender is matched against explains most of the variation between defenders.
* It **does not agree** with an independent measure of defensive impact, and the disagreement is largest for rim protectors.
* Therefore it should not be read as a measure of overall defensive quality or used as a league-wide ranking. It describes how well a defender holds the specific players he is assigned.
* The most likely reason is that matchup data credits only the assigned defender and gives no credit for help defense. This is a hypothesis, not a result.

---

## Limitations

* The metric measures how well a defender holds his **assigned player**, not his total defensive impact.
* Assignment-based matchup data cannot see help defense, rim protection of other players' shots, or switching context.
* Defenders are not assigned randomly: good defenders may draw harder assignments, and teammates and scheme influence every result. Controlling for the opponent mix may therefore remove some real defensive signal along with the role effect.
* Team-adjusted DEF_RATING is itself an imperfect benchmark (it includes teammates and context). The validation result says the two measures do not track each other, not which one is wrong. The role and rim-protector evidence is what points to the matchup score.
* Height and rebound rate are crude stand-ins for position. Real position data was not used.
* The 20- and 40-possession row-level cutoffs originally planned as sensitivity checks were not run. The baseline uses all rows, and the cutoff is applied at the defender level (1,000 possessions).
* Three seasons of data, and the analysis centers on 2022-23.

---

## Possible next steps

1. **Investigate the `HELP_*` columns.** First, inspect a few rows to establish what they record and for whom. Then test (a) whether defenders with high help-defense activity have worse matchup scores, and (b) whether adding help-defense credit improves agreement with DEF_RATING.
2. Use real position data instead of height and rebound rate.
3. Run the row-level cutoff sensitivity checks (20 and 40 possessions).
4. Compare against additional benchmarks and more seasons.

---

## Reproducing the results

Install the requirements (`nba_api`, `pandas`, `numpy`, `matplotlib`) and run the scripts in this order from the project folder. Data are cached as CSV files after the first download.

| Order | Script | What it does |
| --- | --- | --- |
| 1 | `nba_data_test.py` | Downloads the 2022-23 matchup and box-score data |
| 2 | `scores_v3.py` | Builds the matchup suppression scores (writes `defender_scores_v2_2022-23.csv`) |
| 3 | `position_check.py` | Tests the link between score and rebound rate |
| 4 | `position_groups.py` | Downloads heights; compares scores across height groups |
| 5 | `role_adjust.py` | Computes opponent-height role adjustment |
| 6 | `year_over_year.py` | Builds scores for three seasons; year-over-year stability |
| 7 | `team_change_test.py` | Stayers vs. players who changed teams |
| 8 | `rich_role_controls.py` | Adds opponent usage, assist, and rebound controls (Model B) |
| 9 | `bootstrap_shrinkage.py` | Bootstrap standard errors, shrinkage, reliability |
| 10 | `def_rating_check.py` | Comparison with team-adjusted DEF_RATING |
| 11 | `make_figures.py` | Produces the figures and the spot-check table |

Figures are written to the `figures` folder: the baseline fix, score vs. opponent height, variance explained, year-over-year stability, noise vs. possessions, agreement with DEF_RATING, and stayers vs. movers.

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