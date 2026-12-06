import argparse
import sys
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from utils import common_data_funcs as cd
from utils import common_metric_funcs as cmet
from utils import common_model_funcs as cm
from utils import common_plot_funcs as cp
from utils.separators import section, title

TARGET = "points_%"
ALGORITHM = "Ridge"
WINDOWS = cm.WINDOWS
ALPHAS = [0.1, 1, 10, 100, 1000]
SETTINGS = [(alpha, window) for alpha in ALPHAS for window in WINDOWS]
IMPUTER = "iterative"
BLEND = 0.75

CANDIDATES = None

df = cd.load_team_seasons()
known = cd.valid_target_seasons(df, TARGET)
CANDIDATES = [c for c in df.columns if c.startswith(("last_", "players_", "goalies_", "coach_")) and c != "coach_id" and not c.startswith("coach_changed")]
FEATURES = CANDIDATES
OUT = cd.out_dir("prediction_a")


def training_seasons(year, window):
    return cm.training_seasons(df, known, year, window)

def make_model(alpha):
    return cm.pipeline(Ridge(alpha = alpha), scale = True, impute = IMPUTER)

groups, rank_0_to_1, real_rank, predicted_rank = cmet.ranking_groups, cmet.rank_0_to_1, cmet.real_rank, cmet.predicted_rank
rank_error, mae, spearman_by_group = cmet.rank_error, cmet.standings_mae, cmet.spearman_by_group

def predict(year, window, alpha, features = None):
    features = FEATURES if features is None else features
    train = training_seasons(year, window)
    test = df[df["year"] == year]
    model = make_model(alpha).fit(train[features], train[TARGET])
    baseline = test["last_season_points_%"].fillna(train[TARGET].mean())
    ridge = BLEND * pd.Series(model.predict(test[features]), index = test.index) + (1 - BLEND) * baseline
    return test, ridge, baseline

@lru_cache(maxsize = None)
def season_rank_error(year, setting, level = "given"):
    alpha, window = setting
    test, ridge, _ = predict(year, window, alpha)
    return rank_error(test, ridge, level = level)

@lru_cache(maxsize = None)
def baseline_rank_error(year, level = "given"):
    test, _, baseline = predict(year, 1, 1.0)
    return rank_error(test, baseline, level = level)

@lru_cache(maxsize = None)
def season_mae(year, setting):
    alpha, window = setting
    test, ridge, _ = predict(year, window, alpha)
    return mae(test, ridge)

@lru_cache(maxsize = None)
def baseline_mae(year):
    test, _, baseline = predict(year, 1, 1.0)
    return mae(test, baseline)

def choose(year, level = "given"):
    return cm.choose_before(year, known, SETTINGS, lambda y, s: season_rank_error(y, s, level = level), lambda y: baseline_rank_error(y, level = level), higher_is_better = False)

FS_TARGET, FS_METRIC, FS_LOWER_IS_BETTER = TARGET, "rank_error", True

def fs_score(year, features):
    (alpha, window), _ = choose(year)
    test, ridge, baseline = predict(year, window, alpha, features)
    return rank_error(test, ridge), rank_error(test, baseline)

def predict_final(year, level = "given"):
    (alpha, window), _ = choose(year, level = level)
    test, ridge, baseline = predict(year, window, alpha)
    return test, ridge, baseline, (alpha, window)

def build_ranking_table(test, pred, level = "given", has_results = False):
    grp = groups(test, level)
    table = pd.DataFrame({"ranking_group": grp, "team": test["team"], "predicted_points_%": pred.round(3), "predicted_rank_0_to_1": predicted_rank(test, level, pred).round(3)})
    table["predicted_rank"] = table.groupby("ranking_group")["predicted_rank_0_to_1"].rank(method = "first").astype(int)
    if has_results:
        table["real_rank"] = real_rank(test, level).groupby(table["ranking_group"]).rank(method = "first").astype(int)
    table = table.sort_values(["ranking_group", "predicted_rank"])
    cols = ["ranking_group", "predicted_rank"] + (["real_rank"] if has_results else []) + ["team", "predicted_points_%", "predicted_rank_0_to_1"]
    return table[cols]

def parse_args(argv):
    parser = argparse.ArgumentParser(add_help = False)
    parser.add_argument("year", nargs = "?", type = int, default = None)
    parser.add_argument("--level", choices = ["given", "conference", "all"], default = "given", help = "Ranking granularity: given (division/conference/league), conference, or all (full league).")
    args, _ = parser.parse_known_args(argv)
    return args

if __name__ == "__main__":
    args = parse_args(sys.argv[1:])
    year = args.year if args.year is not None else cd.test_season(df, TARGET)
    level = args.level
    if year not in df["year"].values or len([y for y in known if y < year]) < max(WINDOWS) + cm.INNER_SEASONS:
        sys.exit(f"Season {year} can't be predicted: it must be in the data (up to {df['year'].max()}) and have enough seasons with results before it.")
    title(f"Task (a): ranking of season {year} (level={level})")

    (alpha, window), summary = choose(year, level = level)
    inner = [y for y in known if y < year][-cm.INNER_SEASONS :]
    section(f"Setting chosen on the seasons {inner[0]}-{inner[-1]} (rank error 0-1, level={level})")
    pd.set_option("display.width", 200)
    table = summary.copy()
    table.index = pd.MultiIndex.from_tuples(table.index, names = ["alpha", "training_seasons"])
    print(table.round(3).to_string())
    print(f"Baseline (last season's points %): mean rank error {np.mean([baseline_rank_error(y, level = level) for y in inner]):.4f} | mean MAE {np.mean([baseline_mae(y) for y in inner]):.2f}")
    print(f"-> Rule ({cm.SETTING_RULE}): alpha {alpha}, {window} seasons")
    table.round(4).to_csv(OUT / f"setting_choice_{level}_{year}.csv")
    pd.DataFrame([{"parameter": "alpha", "value": alpha, "window": window, "level": level}]).to_csv(OUT / f"final_setting_{level}_{year}.csv", index = False)
    chosen = pd.DataFrame({f"Ridge, {w} seasons": [season_rank_error(y, (alpha, w), level = level) for y in inner] for w in WINDOWS}, index = inner)
    ax = chosen.plot(figsize = (9, 5), marker = "o")
    ax.plot(inner, [baseline_rank_error(y, level = level) for y in inner], color = "black", linestyle = "--", label = "Baseline (last season)")
    ax.legend()
    plt.xlabel("season")
    plt.ylabel("Mean rank error (0 to 1)")
    plt.title(f"Task (a): Rank error per inner season and training window (alpha {alpha}, {level})")
    cp.save_fig(OUT / f"setting_choice_{level}_{year}.png")

    test, ridge, baseline = predict(year, window, alpha)
    has_results = test[TARGET].notna().all()
    final = build_ranking_table(test, ridge, level = level, has_results = has_results)
    out_csv = OUT / f"prediction_{level}_{year}.csv"
    final.to_csv(out_csv, index = False)

    train_years = training_seasons(year, window)["year"]
    section(f"Season {year} ({level}): {BLEND} x Ridge (alpha {alpha}, last {window} seasons, {train_years.min()}-{train_years.max()}) + {1 - BLEND} x last season")
    for group, rows in final.groupby("ranking_group"):
        print(f"\n{group}")
        print(rows.drop(columns = "ranking_group").to_string(index = False))
    print(f"\nSaved {cd.rel(out_csv)}")

    if has_results:
        section("Errors in this season")
        print(f"Rank error (0 to 1, {level}): Ridge {rank_error(test, ridge, level = level):.3f} | baseline {rank_error(test, baseline, level = level):.3f}")
        print(f"Spearman by group ({level}): Ridge {spearman_by_group(test, ridge, level = level):.3f} | baseline {spearman_by_group(test, baseline, level = level):.3f}")
        print(f"MAE (standings points per team): Ridge {mae(test, ridge):.1f} | baseline {mae(test, baseline):.1f}")