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
    return cm.pipeline(Ridge(alpha = alpha), impute = IMPUTER)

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
def season_mae(year, setting):
    alpha, window = setting
    test, ridge, _ = predict(year, window, alpha)
    return mae(test, ridge)

@lru_cache(maxsize = None)
def baseline_mae(year):
    test, _, baseline = predict(year, 1, 1.0)
    return mae(test, baseline)

def choose(year):
    return cm.choose_before(year, known, SETTINGS, season_mae, baseline_mae)

FS_TARGET, FS_METRIC, FS_LOWER_IS_BETTER = TARGET, "MAE", True

def fs_score(year, features):
    test, ridge, baseline = predict(year, 5, 100, features)
    return mae(test, ridge), mae(test, baseline)

def predict_final(year):
    (alpha, window), _ = choose(year)
    test, ridge, baseline = predict(year, window, alpha)
    return test, ridge, baseline, (alpha, window)

if __name__ == "__main__":
    year = int(sys.argv[1]) if len(sys.argv) > 1 else cd.test_season(df, TARGET)
    if year not in df["year"].values or len([y for y in known if y < year]) < max(WINDOWS) + cm.INNER_SEASONS:
        sys.exit(f"Season {year} can't be predicted: it must be in the data (up to {df['year'].max()}) and have enough seasons with results before it.")
    title(f"Task (a): ranking of season {year}")

    (alpha, window), summary = choose(year)
    inner = [y for y in known if y < year][-cm.INNER_SEASONS :]
    section(f"Setting chosen on the seasons {inner[0]}-{inner[-1]} (MAE in standings points per team)")
    pd.set_option("display.width", 200)
    table = summary.copy()
    table.index = pd.MultiIndex.from_tuples(table.index, names = ["alpha", "training_seasons"])
    print(table.round(3).to_string())
    print(f"Baseline (last season's points %): mean MAE {np.mean([baseline_mae(y) for y in inner]):.2f}")
    print(f"-> Rule ({cm.SETTING_RULE}): alpha {alpha}, {window} seasons")
    table.round(4).to_csv(OUT / f"setting_choice_{year}.csv")
    pd.DataFrame([{"parameter": "alpha", "value": alpha, "window": window}]).to_csv(OUT / f"final_setting_{year}.csv", index = False)
    chosen = pd.DataFrame({f"Ridge, {w} seasons": [season_mae(y, (alpha, w)) for y in inner] for w in WINDOWS}, index = inner)
    ax = chosen.plot(figsize = (9, 5), marker = "o")
    ax.plot(inner, [baseline_mae(y) for y in inner], color = "black", linestyle = "--", label = "Baseline (last season)")
    ax.legend()
    plt.xlabel("season")
    plt.ylabel("MAE (standings points per team)")
    plt.title(f"Task (a): MAE per inner season and training window (alpha {alpha})")
    cp.save_fig(OUT / f"setting_choice_{year}.png")

    test, ridge, baseline = predict(year, window, alpha)
    has_results = test[TARGET].notna().all()
    final = pd.DataFrame({"ranking_group": groups(test, "given"), "team": test["team"], "predicted_points_%": ridge.round(3), "predicted_rank_0_to_1": predicted_rank(test, "given", ridge).round(3)})
    final["predicted_rank"] = final.groupby("ranking_group")["predicted_rank_0_to_1"].rank(method = "first").astype(int)
    if has_results:
        final["real_rank"] = real_rank(test, "given").groupby(final["ranking_group"]).rank(method = "first").astype(int)
    final = final.sort_values(["ranking_group", "predicted_rank"])
    cols = ["ranking_group", "predicted_rank"] + (["real_rank"] if has_results else []) + ["team", "predicted_points_%", "predicted_rank_0_to_1"]
    final = final[cols]
    final.to_csv(OUT / f"prediction_{year}.csv", index = False)

    train_years = training_seasons(year, window)["year"]
    section(f"Season {year}: {BLEND} x Ridge (alpha {alpha}, last {window} seasons, {train_years.min()}-{train_years.max()}) + {1 - BLEND} x last season")
    for group, rows in final.groupby("ranking_group"):
        print(f"\n{group}")
        print(rows.drop(columns = "ranking_group").to_string(index = False))
    print(f"\nSaved {cd.rel(OUT / f'prediction_{year}.csv')}")

    if has_results:
        section("Errors in this season")
        print(f"Rank error (0 to 1): Ridge {rank_error(test, ridge):.3f} | baseline {rank_error(test, baseline):.3f}")
        print(f"MAE (standings points per team): Ridge {mae(test, ridge):.1f} | baseline {mae(test, baseline):.1f}")
