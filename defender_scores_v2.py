from nba_api.stats.endpoints import leagueseasonmatchups

SEASON = "2022-23"

m = leagueseasonmatchups.LeagueSeasonMatchups(
    season=SEASON,
    season_type_playoffs="Regular Season",
    timeout=120,
).get_data_frames()[0]

print(m.shape)
print(m.columns.tolist())