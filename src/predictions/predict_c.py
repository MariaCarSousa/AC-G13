import sys
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from utils import common_data_funcs as cd
from utils import common_metric_funcs as cmet
from utils import common_model_funcs as cm
from utils import common_plot_funcs as cp
from utils.separators import section, title

TARGET = "pim"
TEAM = "PHI"
WINDOWS = cm.WINDOWS
ALGORITHM = "Random forest"
PARAMETER, VALUES = "min_samples_leaf", [5, 20, 50, 100]
SETTINGS = [(v, window) for v in VALUES for window in WINDOWS]
IMPUTER = "iterative"
CANDIDATES = ["last_season_pim", "last_season_gp", "last_3_seasons_pim", "last_3_seasons_pim_per_game", "last_3_seasons_gp", "career_pim", "career_gp", "career_seasons", "seasons_since_last_played", "career_pim_per_point", "career_100_pim_seasons", "last_season_points_per_game", "last_season_plus_minus_per_game", "last_season_pp_points_per_game", "last_season_sh_points_per_game", "last_season_shots_per_game", "career_points_per_game", "changed_team", "team_last_season_pim_vs_league", "league_last_season_pim_per_game", "age", "height", "weight", "is_goalie", "is_defenceman", "is_winger", "no_nhl_history"]
FEATURES = CANDIDATES

df = cd.load_player_seasons()
has_results = df.groupby("year")[TARGET].apply(lambda s: s.notna().any())
known = sorted(has_results[has_results].index)
OUT = cd.out_dir("prediction_c")


def training_seasons(year, window):
    rows = cm.training_seasons(df, known, year, window)
    return rows[rows[TARGET].notna()]

def season(year):
    rows = df[df["year"] == year]
    return rows[rows[TARGET].notna()] if year in known else rows

def is_team(rows):
    return (rows["franchID"] == TEAM) & (rows["team_id"] == TEAM)

def baseline(test, train):
    position_median = test["position"].map(train.groupby("position")[TARGET].median()).fillna(train[TARGET].median())
    return test["last_season_pim"].fillna(position_median)

def make_model(value):
    return cm.pipeline(RandomForestRegressor(n_estimators = 200, min_samples_leaf = value, max_features = 0.33, random_state = 0, n_jobs = -1), scale = False, impute = IMPUTER)

def predict(year, window, value, features = None):
    features = FEATURES if features is None else features
    train, test = training_seasons(year, window), season(year)
    model = make_model(value).fit(train[features], train[TARGET])
    pred = pd.Series(np.clip(model.predict(test[features]), 0, None), index = test.index)
    return test, pred, baseline(test, train)

def scores(test, pred):
    team = is_team(test).to_numpy()
    out = {}
    for suffix, m in [("", np.ones(len(test), dtype = bool)), ("_phi", team)]:
        y, p = test[TARGET].to_numpy(float)[m], np.asarray(pred, dtype = float)[m]
        out[f"mae{suffix}"], out[f"rmse{suffix}"] = cmet.mae(y, p), cmet.rmse(y, p)
        out[f"spearman{suffix}"] = cmet.spearman(y, p) if np.std(p) > 0 else np.nan
    return out

@lru_cache(maxsize = None)
def season_mae(year, setting):
    value, window = setting
    test, pred, _ = predict(year, window, value)
    return cmet.mae(test[TARGET], pred)

@lru_cache(maxsize = None)
def baseline_mae(year):
    test, _, base = predict(year, 1, VALUES[0])
    return cmet.mae(test[TARGET], base)

def choose(year):
    return cm.choose_before(year, known, SETTINGS, season_mae, baseline_mae)

FS_TARGET, FS_METRIC, FS_LOWER_IS_BETTER = TARGET, "MAE", True
FS_SETTING = (20, 9)

def fs_score(year, features):
    value, window = FS_SETTING
    train, test = training_seasons(year, window), season(year)
    light = cm.pipeline(RandomForestRegressor(n_estimators = 50, min_samples_leaf = value, max_features = 0.33, random_state = 0, n_jobs = -1), scale = False, impute = "median")
    pred = np.clip(light.fit(train[features], train[TARGET]).predict(test[features]), 0, None)
    return cmet.mae(test[TARGET], pred), cmet.mae(test[TARGET], baseline(test, train))

def predict_final(year):
    (value, window), _ = choose(year)
    test, pred, base = predict(year, window, value)
    return test, pred, base, (value, window)

if __name__ == "__main__":
    year = int(sys.argv[1]) if len(sys.argv) > 1 else (max(df["year"]) if max(df["year"]) not in known else None)
    if year is None:
        print(f"No test season: the players of the season to predict are only known from the teacher's files (put them in {cd.rel(cd.TESTING_DATA)} and run create_db and data_preparation again).")
        sys.exit(0)
    if year not in df["year"].values or len([y for y in known if y < year]) < max(WINDOWS) + cm.INNER_SEASONS:
        sys.exit(f"Season {year} can't be predicted: it must be in the data and have enough seasons with results before it.")
    title(f"Task (c): penalty minutes of the Flyers' players, season {year}")

    (value, window), summary = choose(year)
    inner = [y for y in known if y < year][-cm.INNER_SEASONS :]
    section(f"Setting chosen on the seasons {inner[0]}-{inner[-1]} (MAE in penalty minutes per player)")
    pd.set_option("display.width", 200)
    table = summary.copy()
    table.index = pd.MultiIndex.from_tuples(table.index, names = [PARAMETER, "training_seasons"])
    print(table.round(3).to_string())
    print(f"Baseline (last season's PIM): mean MAE {np.mean([baseline_mae(y) for y in inner]):.2f}")
    print(f"-> Rule ({cm.SETTING_RULE}): {PARAMETER} {value}, {window} seasons")
    
    table.round(4).to_csv(OUT / f"setting_choice_{year}.csv")
    pd.DataFrame([{"parameter": PARAMETER, "value": value, "window": window}]).to_csv(OUT / f"final_setting_{year}.csv", index = False)
    chosen = pd.DataFrame({f"{ALGORITHM}, {w} seasons": [season_mae(y, (value, w)) for y in inner] for w in WINDOWS}, index = inner)
    ax = chosen.plot(figsize = (9, 5), marker = "o")
    ax.plot(inner, [baseline_mae(y) for y in inner], color = "black", linestyle = "--", label = "Baseline (last season)")
    ax.legend()
    plt.xlabel("season")
    plt.ylabel("MAE (penalty minutes per player)")
    plt.title(f"Task (c): MAE per inner season and training window ({PARAMETER} {value})")
    cp.save_fig(OUT / f"setting_choice_{year}.png")

    test, pred, base = predict(year, window, value)
    team = is_team(test).values
    final = pd.DataFrame({"player": test["name"], "playerID": test["playerID"], "position": test["position"], "age": test["age"], "last_season_pim": test["last_season_pim"], "predicted_pim": pred.round(0).astype(int)})[team]
    if year in known:
        final["real_pim"] = test.loc[team, TARGET].astype(int)
    final = final.sort_values("predicted_pim", ascending = False)
    final.to_csv(OUT / f"prediction_{year}.csv", index = False)
    train_years = training_seasons(year, window)["year"]
    section(f"Season {year}: {ALGORITHM} ({PARAMETER} {value}) trained on {train_years.min()}-{train_years.max()}: the Flyers' players")
    print(final.to_string(index = False))
    print(f"\nSaved {cd.rel(OUT / f'prediction_{year}.csv')}")
    
    if year in known:
        s = scores(test, pred)
        b = scores(test, base)
        section("Errors in this season")
        print(f"All players: MAE {s['mae']:.1f} (baseline {b['mae']:.1f}), Spearman {s['spearman']:.3f} (baseline {b['spearman']:.3f})")
        print(f"Flyers: MAE {s['mae_phi']:.1f} (baseline {b['mae_phi']:.1f})")
