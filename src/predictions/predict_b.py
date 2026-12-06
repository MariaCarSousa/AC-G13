import sys
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression

from utils import common_data_funcs as cd
from utils import common_metric_funcs as cmet
from utils import common_model_funcs as cm
from utils import common_plot_funcs as cp
from utils.separators import section, title


TARGET = "coach_changed_in_season"
TRAIN_TARGET = TARGET
WINDOWS = cm.WINDOWS
ALGORITHM = "Logistic regression"
PARAMETER, VALUES = "C", [0.01, 0.1, 1, 10]
SETTINGS = [(v, window) for v in VALUES for window in WINDOWS]
IMPUTER = "median"
BALANCE = "class weights"
DROP_OUTLIERS = True

df = cd.load_team_seasons()
known = cd.valid_target_seasons(df, TARGET)
CANDIDATES = [c for c in df.columns if c.startswith(("last_", "players_", "goalies_", "coach_")) and c != "coach_id" and not c.startswith("coach_changed")]
FEATURES = CANDIDATES
OUT = cd.out_dir("prediction_b")


def training_seasons(year, window):
    return cm.training_seasons(df, known, year, window, target = TARGET)

def estimator(value, balance = None):
    balance = BALANCE if balance is None else balance
    return LogisticRegression(C = value, class_weight = "balanced" if balance == "class weights" else None, max_iter = 5000)

def make_model(value, balance = None, impute = None):
    balance = BALANCE if balance is None else balance
    est = estimator(value, balance)
    if balance in ("under", "over", "smote"):
        est = cm.Resampled(est, method = balance)
    return cm.pipeline(est, scale = True, impute = IMPUTER if impute is None else impute)


def outliers(train, features, share = 0.05):
    z = cm.pipeline(IsolationForest(n_estimators = 200, contamination = share, random_state = 0)).fit(train[features]).predict(train[features])
    return pd.Series(z == -1, index = train.index)

def predict(year, window, value, features = None, model = None, train_target = None):
    features = FEATURES if features is None else features
    train = training_seasons(year, window)
    if DROP_OUTLIERS and model is None:
        train = train[~outliers(train, features)]
    test = df[df["year"] == year]
    y = train[TRAIN_TARGET if train_target is None else train_target].astype(int)
    k = round(train[TARGET].astype(int).mean() * len(test))
    if y.nunique() < 2:
        prob = np.zeros(len(test))
    else:
        m = (model or make_model(value)).fit(train[features], y)
        prob = cm.score(m, test[features])
    return test, prob, cmet.top_k(prob, k), k

def scores(test, prob, pred, k):
    y = test[TARGET].astype(int).values
    out = cmet.classification(y, pred, prob)
    changes = y.sum()
    random_right = k * changes / len(y)
    out.update({"real_changes": int(changes), "predicted_changes": int(pred.sum()), "random_k_f1": 2 * random_right / (k + changes) if k + changes else 0.0})
    return out

@lru_cache(maxsize = None)
def season_auc(year, setting):
    value, window = setting
    return scores(*predict(year, window, value))["auc"]

def random_auc(year):
    return 0.5

def choose(year):
    return cm.choose_before(year, known, SETTINGS, season_auc, random_auc, higher_is_better = True)

FS_TARGET, FS_METRIC, FS_LOWER_IS_BETTER = TRAIN_TARGET, "AUC", False
FS_SETTING = (0.1, 9)

def fs_score(year, features):
    value, window = FS_SETTING
    return scores(*predict(year, window, value, features))["auc"], 0.5

def predict_final(year):
    (value, window), _ = choose(year)
    test, prob, pred, k = predict(year, window, value)
    return test, prob, pred, k, (value, window)

if __name__ == "__main__":
    year = int(sys.argv[1]) if len(sys.argv) > 1 else cd.test_season(df, TARGET)
    if year not in df["year"].values or len([y for y in known if y < year]) < max(WINDOWS) + cm.INNER_SEASONS:
        sys.exit(f"Season {year} can't be predicted: it must be in the data (up to {df['year'].max()}) and have enough seasons with results before it.")
    title(f"Task (b): coach changes in season {year}")

    (value, window), summary = choose(year)
    inner = [y for y in known if y < year][-cm.INNER_SEASONS :]
    section(f"Setting chosen on the seasons {inner[0]}-{inner[-1]} (AUC, higher is better; random teams = 0.5)")
    pd.set_option("display.width", 200)
    table = summary.copy()
    table.index = pd.MultiIndex.from_tuples(table.index, names = [PARAMETER, "training_seasons"])
    print(table.round(3).to_string())
    print(f"-> Rule ({cm.SETTING_RULE}): {PARAMETER} {value}, {window} seasons")
    
    table.round(4).to_csv(OUT / f"setting_choice_{year}.csv")
    pd.DataFrame([{"parameter": PARAMETER, "value": value, "window": window}]).to_csv(OUT / f"final_setting_{year}.csv", index = False)
    chosen = pd.DataFrame({f"{ALGORITHM}, {w} seasons": [season_auc(y, (value, w)) for y in inner] for w in WINDOWS}, index = inner)
    ax = chosen.plot(figsize = (9, 5), marker = "o")
    ax.axhline(0.5, color = "black", linestyle = "--", label = "Random teams")
    ax.legend()
    plt.xlabel("season")
    plt.ylabel("AUC")
    plt.title(f"Task (b): AUC per inner season and training window ({PARAMETER} {value})")
    cp.save_fig(OUT / f"setting_choice_{year}.png")

    test, prob, pred, k = predict(year, window, value)
    has_results = test[TARGET].notna().all()
    final = pd.DataFrame({"team": test["team"], "ranking_group": test["ranking_group"], "coach_at_start": test["coach_id"], "change_probability": np.round(prob, 3), "predicted_change": pred})
    if has_results:
        final["real_change"] = test[TARGET].astype(int)
    final = final.sort_values("change_probability", ascending = False)
    final.to_csv(OUT / f"prediction_{year}.csv", index = False)

    train_years = training_seasons(year, window)["year"]
    section(f"Season {year}: {ALGORITHM} ({PARAMETER} {value}) trained on {train_years.min()}-{train_years.max()}, change predicted for the top {k} teams")
    print(final.to_string(index = False))
    print(f"\n{final['predicted_change'].sum()} teams predicted to change coach. Saved {cd.rel(OUT / f'prediction_{year}.csv')}")

    if has_results:
        s = scores(test, prob, pred, k)
        section("Errors in this season")
        print(f"Right {s['tp']} of {s['real_changes']} changes, F1 {s['f1']:.3f} (random k teams {s['random_k_f1']:.3f}), AUC {s['auc']:.3f}")
