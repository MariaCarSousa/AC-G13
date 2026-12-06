import sys
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestRegressor

from utils import common_data_funcs as cd
from utils import common_metric_funcs as cmet
from utils import common_model_funcs as cm
from utils import common_plot_funcs as cp
from utils.separators import section, title

TARGET = "points_%"
ALGORITHM = "Random forest"
WINDOWS = cm.WINDOWS
PARAMETER, VALUES = "min_samples_leaf", [1, 5, 20, 50]
SETTINGS = [(v, window) for v in VALUES for window in WINDOWS]
IMPUTER = "knn"
BLEND = 0.75
DROP_OUTLIERS = False

df = cd.load_team_seasons()
known = cd.valid_target_seasons(df, TARGET)
CANDIDATES = cd.team_candidates(df)
FEATURES = CANDIDATES
OUT = cd.out_dir("prediction_a")
LEVELS = {"D": ("given", "division", ""), "C": ("conference", "conference", "_by_conference"), "A": ("all teams", "all teams", "_all_teams")}


def training_seasons(year, window):
    return cm.training_seasons(df, known, year, window)

def make_model(value):
    return cm.pipeline(RandomForestRegressor(n_estimators = 200, min_samples_leaf = value, max_features = "sqrt", random_state = 0, n_jobs = -1), scale = False, impute = IMPUTER)

def outliers(train, features, share = 0.05):
    flags = cm.pipeline(IsolationForest(n_estimators = 200, contamination = share, random_state = 0)).fit(train[features]).predict(train[features])
    return pd.Series(flags == -1, index = train.index)

groups, rank_0_to_1, real_rank, predicted_rank = cmet.ranking_groups, cmet.rank_0_to_1, cmet.real_rank, cmet.predicted_rank
rank_error, mae, spearman_by_group = cmet.rank_error, cmet.standings_mae, cmet.spearman_by_group

def predict(year, window, value, features = None):
    features = FEATURES if features is None else features
    train = training_seasons(year, window)
    if DROP_OUTLIERS:
        train = train[~outliers(train, features)]
    test = df[df["year"] == year]
    model = make_model(value).fit(train[features], train[TARGET])
    baseline = test["last_season_points_%"].fillna(train[TARGET].mean())
    blended = BLEND * pd.Series(model.predict(test[features]), index = test.index) + (1 - BLEND) * baseline
    return test, blended, baseline

@lru_cache(maxsize = None)
def predict_setting(year, setting):
    value, window = setting
    return predict(year, window, value)

@lru_cache(maxsize = None)
def season_rank_error(year, setting, level = "given"):
    test, pred, _ = predict_setting(year, setting)
    return rank_error(test, pred, level)

@lru_cache(maxsize = None)
def baseline_rank_error(year, level = "given"):
    test, _, baseline = predict_setting(year, (VALUES[0], 1))
    return rank_error(test, baseline, level)

def baseline_mae(year):
    test, _, baseline = predict_setting(year, (VALUES[0], 1))
    return mae(test, baseline)

def choose(year, level = "given"):
    return cm.choose_before(year, known, SETTINGS, lambda y, s: season_rank_error(y, s, level), lambda y: baseline_rank_error(y, level))

FS_TARGET, FS_METRIC, FS_LOWER_IS_BETTER = TARGET, "MAE", True
FS_SETTING = (1, 9)

def fs_score(year, features):
    value, window = FS_SETTING
    test, pred, baseline = predict(year, window, value, features)
    return mae(test, pred), mae(test, baseline)

def predict_final(year, level = "given"):
    (value, window), _ = choose(year, level)
    test, pred, baseline = predict(year, window, value)
    return test, pred, baseline, (value, window)

def build_ranking_table(test, pred, level, has_results):
    table = pd.DataFrame({"ranking_group": groups(test, level), "team": test["team"], "predicted_points_%": pred.round(3), "predicted_rank_0_to_1": predicted_rank(test, level, pred).round(3)})
    table["predicted_rank"] = table.groupby("ranking_group")["predicted_rank_0_to_1"].rank(method = "first").astype(int)
    if has_results:
        table["real_rank"] = real_rank(test, level).groupby(table["ranking_group"]).rank(method = "first").astype(int)
    table = table.sort_values(["ranking_group", "predicted_rank"])
    return table[["ranking_group", "predicted_rank"] + (["real_rank"] if has_results else []) + ["team", "predicted_points_%", "predicted_rank_0_to_1"]]

if __name__ == "__main__":
    args = sys.argv[1:]
    year = next((int(a) for a in args if a.isdigit()), None) or cd.test_season(df, TARGET)
    levels = next((a.upper() for a in args if not a.isdigit()), "D")
    if any(letter not in LEVELS for letter in levels):
        sys.exit(f"Unknown ranking level '{levels}': use D (per division), C (per conference), A (all teams, no split) or a combination such as DCA.")
    if year not in df["year"].values or len([y for y in known if y < year]) < max(WINDOWS) + cm.INNER_SEASONS:
        sys.exit(f"Season {year} can't be predicted: it must be in the data (up to {df['year'].max()}) and have enough seasons with results before it.")
    title(f"Task (a): ranking of season {year}")
    pd.set_option("display.width", 200)
    inner = [y for y in known if y < year][-cm.INNER_SEASONS :]
    for letter in dict.fromkeys(levels):
        level, name, suffix = LEVELS[letter]
        (value, window), summary = choose(year, level)
        section(f"Ranking {name}: setting chosen on the seasons {inner[0]}-{inner[-1]} (rank error 0 to 1, lower is better)")
        table = summary.copy()
        table.index = pd.MultiIndex.from_tuples(table.index, names = [PARAMETER, "training_seasons"])
        print(table.round(3).to_string())
        print(f"Baseline (last season's points %): mean rank error {np.mean([baseline_rank_error(y, level) for y in inner]):.3f}, mean MAE {np.mean([baseline_mae(y) for y in inner]):.2f}")
        print(f"--> Rule ({cm.SETTING_RULE}): {PARAMETER} {value}, {window} seasons")
        table.round(4).to_csv(OUT / f"setting_choice_{year}{suffix}.csv")
        pd.DataFrame([{"parameter": PARAMETER, "value": value, "window": window}]).to_csv(OUT / f"final_setting_{year}{suffix}.csv", index = False)
        chosen = pd.DataFrame({f"{ALGORITHM}, {w} seasons": [season_rank_error(y, (value, w), level) for y in inner] for w in WINDOWS}, index = inner)
        ax = chosen.plot(figsize = (9, 5), marker = "o")
        ax.plot(inner, [baseline_rank_error(y, level) for y in inner], color = "black", linestyle = "--", label = "Baseline (last season)")
        ax.legend()
        plt.xlabel("season")
        plt.ylabel("mean rank error (0 to 1)")
        plt.title(f"Task (a): rank error per inner season and training window ({PARAMETER} {value}, ranking {name})")
        cp.save_fig(OUT / f"setting_choice_{year}{suffix}.png")

        test, pred, baseline = predict(year, window, value)
        has_results = test[TARGET].notna().all()
        train_years = training_seasons(year, window)["year"]
        trained = f"{train_years.min()}" if train_years.min() == train_years.max() else f"{train_years.min()}-{train_years.max()}"
        section(f"Season {year}, ranking {name}: {BLEND} x {ALGORITHM} ({PARAMETER} {value}, last {window} seasons, {trained}, {IMPUTER} imputer{', outliers removed' if DROP_OUTLIERS else ''}) + {1 - BLEND} x last season")
        final = build_ranking_table(test, pred, level, has_results)
        out_file = OUT / f"prediction_{year}{suffix}.csv"
        final.to_csv(out_file, index = False)
        for group, rows in final.groupby("ranking_group"):
            print(f"\n{group}")
            print(rows.drop(columns = "ranking_group").to_string(index = False))
        print(f"\nSaved {cd.rel(out_file)}")
        if has_results:
            print(f"Rank error (0 to 1): {ALGORITHM} {rank_error(test, pred, level):.3f} | baseline {rank_error(test, baseline, level):.3f}")
            print(f"Spearman inside each group: {ALGORITHM} {spearman_by_group(test, pred, level):.3f} | baseline {spearman_by_group(test, baseline, level):.3f}")
            print(f"MAE (standings points per team): {ALGORITHM} {mae(test, pred):.1f} | baseline {mae(test, baseline):.1f}")
