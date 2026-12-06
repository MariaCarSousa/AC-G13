import sqlite3
from pathlib import Path

import pandas as pd

ROOT_PROJ_PATH = Path(__file__).resolve().parent.parent
TRAINING_DATA = ROOT_PROJ_PATH / "input" / "training_data"
TESTING_DATA = ROOT_PROJ_PATH / "input" / "testing_data" 
OUTPUT = ROOT_PROJ_PATH / "output"
DB_ALL = OUTPUT / "database" / "hockey.db"
DB_TRAINING = OUTPUT / "database" / "hockey_training.db"
PREPARED = OUTPUT / "data_preparation" 
PLAYER_CANDIDATES = [
    "last_season_pim", "last_season_gp", "last_3_seasons_pim", "last_3_seasons_pim_per_game", "last_3_seasons_gp", "career_pim", "career_gp", "career_seasons", "seasons_since_last_played", "career_pim_per_point", "career_100_pim_seasons",
    "last_season_points_per_game", "last_season_plus_minus_per_game", "last_season_pp_points_per_game", "last_season_sh_points_per_game", "last_season_shots_per_game", "career_points_per_game",
    "changed_team", "team_last_season_pim_vs_league", "league_last_season_pim_per_game", "age", "height", "weight", "is_goalie", "is_defenceman", "is_winger", "no_nhl_history",
]

TEXT_COLUMNS = {"playerID", "coachID", "hofID", "legendsID", "ihdbID", "hrefID", "tmID", "franchID", "lgID", "confID", "divID", "oppID", "tmIDWinner", "tmIDLoser", "lgIDWinner", "lgIDLoser", "IDgoalie1", "IDgoalie2", "ID", "Code"}

def _convert_column(col):
    values = col.str.strip().replace("", pd.NA)
    non_missing = values.dropna()
    if non_missing.empty:
        return values
    numbers = pd.to_numeric(non_missing, errors = "coerce")
    if numbers.isna().any():
        return values
    numbers = pd.to_numeric(values)
    if (numbers.dropna() % 1 == 0).all():
        return numbers.astype("Int64")
    return numbers.astype("Float64")


def rel(path):
    try:
        return Path(path).resolve().relative_to(ROOT_PROJ_PATH).as_posix()
    except ValueError:
        return str(path)

def out_dir(*parts):
    path = OUTPUT.joinpath(*parts)
    path.mkdir(parents = True, exist_ok = True)
    return path

def read_raw(path):
    return pd.read_csv(path, dtype = str, keep_default_na = False)

def typed(df):
    for c in df.columns:
        if c in TEXT_COLUMNS:
            df[c] = df[c].str.strip().replace("", pd.NA)
        else:
            df[c] = _convert_column(df[c])
    return df

def load_table(name, folder = TRAINING_DATA):
    return typed(read_raw(folder / f"{name}.csv"))

def run_sql_query(query, db = DB_TRAINING):
    con = sqlite3.connect(db)
    result = pd.read_sql(query, con)
    con.close()
    return result

def load_team_seasons():
    df = pd.read_csv(PREPARED / "team_seasons.csv")
    return df.sort_values(["year", "team_id"]).reset_index(drop = True)

def load_player_seasons():
    df = pd.read_csv(PREPARED / "player_seasons.csv")
    return df.sort_values(["year", "team_id", "playerID"]).reset_index(drop = True)

def valid_target_seasons(df, target):
    return sorted(df.loc[df[target].notna(), "year"].unique())

def test_season(df, target):
    later = df.loc[df["year"] > max(valid_target_seasons(df, target)), "year"]
    return int(later.min()) if len(later) else None

def team_candidates(df):
    return [c for c in df.columns if c.startswith(("last_", "players_", "goalies_", "coach_")) and c != "coach_id" and not c.startswith("coach_changed")]
