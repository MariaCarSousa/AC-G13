import sqlite3

import pandas as pd

from utils import common_data_funcs as cd
from utils.separators import section, title

title("Cleaning the team table (team_seasons.csv)")
df = pd.read_csv(cd.PREPARED / "team_seasons_raw.csv")
conn = sqlite3.connect(cd.DB_ALL)


# Several players have no height and weight. The data quality analysis compared ways to fill them by hiding known values and the median of the players of the same decade (of their first season) and position was the best.
section("1. Height and weight of the players")
size = pd.read_sql("SELECT m.playerID, m.pos, m.height, m.weight, MIN(s.year) AS first_season FROM Master m JOIN Scoring s ON s.playerID = m.playerID GROUP BY m.playerID", conn)
missing = size["height"].isna().sum()
size["decade"] = size["first_season"] // 10 * 10
size["pos_group"] = size["pos"].str[0].map({"D": "defense", "G": "goalie"}).fillna("forward")
size.loc[size["pos"].isna(), "pos_group"] = "unknown"
for col in ["height", "weight"]:
    by_group = size.groupby(["decade", "pos_group"])[col].transform("median")
    by_decade = size.groupby("decade")[col].transform("median")
    size[col] = size[col].fillna(by_group).fillna(by_decade).fillna(size[col].median())
team_players = pd.read_sql("SELECT year, tmID, playerID FROM team_players", conn).merge(size[["playerID", "height", "weight"]], on = "playerID", how = "left")
averages = team_players.groupby(["year", "tmID"])[["height", "weight"]].mean().rename(columns = {"height": "players_avg_height", "weight": "players_avg_weight"}).reset_index().rename(columns = {"tmID": "team_id"})
df = df.drop(columns = ["players_avg_height", "players_avg_weight"]).merge(averages, on = ["year", "team_id"], how = "left")
print(f"{missing} players without height and weight filled; team averages recomputed for {averages.shape[0]} team-seasons.")

# When a season has no coach in the data, the coach columns say 0 seasons, 0 awards, etc etc, which could be taken as actual 0s, so better to leave emoty, then filled by each model
section("2. Coach columns of seasons without a coach")
no_coach = df["coach_id"].isna()
not_known_yet = ["coach_new_this_season", "coach_seasons_with_team", "coach_seasons_total", "coach_win_%", "coach_playoff_wins", "coach_awards", "coach_last_season_win_%_with_team", "coach_hired_during_last_season"]
df.loc[no_coach, not_known_yet] = None
print(f"{no_coach.sum()} team-seasons without a coach in the data now have their coach columns left empty.")

section("3. First-time coaches")
df["coach_first_time"] = (df["coach_seasons_total"] == 0).astype(float).where(~no_coach)
print(f"{int(df['coach_first_time'].sum())} team-seasons start with a first-time head coach.")


order = [c for c in pd.read_csv(cd.PREPARED / "team_seasons_raw.csv", nrows = 0).columns]
df = df[order + ["coach_first_time"]]

# Correct this again: yes/no columns and counts as whole numbers, rest with 3 decimals
whole_numbers = ["points", "games", "wins", "goal_difference", "rank_in_group", "coach_changed_in_season", "coach_hired_during_last_season", "coach_first_time", "last_5_seasons_coaches_used", "penalty_minutes", "last_season_made_playoffs", "last_season_playoff_wins", "players_last_season_points", "players_with_20_goals", "players_awards", "coach_new_this_season", "last_season_coach_changed", "coach_seasons_with_team", "coach_seasons_total", "coach_playoff_wins", "coach_awards"]
df[whole_numbers] = df[whole_numbers].astype("Int64")
df = df.round(3)
df.to_sql("team_seasons", conn, if_exists = "replace", index = False)
conn.close()
df.to_csv(cd.PREPARED / "team_seasons.csv", index = False)
print(f"\nSaved {cd.rel(cd.PREPARED / 'team_seasons.csv')}: {df.shape[0]} rows, {df.shape[1]} columns.")
