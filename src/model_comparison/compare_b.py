import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from utils import common_data_funcs as cd
from utils import common_metric_funcs as cmet
from utils import common_model_funcs as cm
from utils import common_plot_funcs as cp
from utils.separators import section, title

warnings.filterwarnings("ignore")
OUT = cd.out_dir("model_evaluation", "compare_b")
cp.set_theme()
pd.set_option("display.width", 220)
WINDOW = 9
DEVELOPMENT = cm.DEVELOPMENT_YEARS # 1995 to 2003
TARGET = "coach_changed_in_season"

FEATURES = [
    "last_season_points_%", "last_3_seasons_points_%", "last_season_points_%_change", "last_season_rank_0_to_1", "last_season_goals_for_per_game", "last_season_goals_against_per_game", "last_season_power_play_%", "last_season_penalty_kill_%", "last_season_penalty_minutes_per_game", "last_season_made_playoffs", "last_season_playoff_wins",
    "players_avg_age", "players_last_season_points", "top3_players_points_per_game", "players_with_20_goals", "players_awards", "goalies_last_season_save_%", "goalies_last_season_goals_against_per_60",
    "coach_new_this_season", "last_season_coach_changed", "coach_seasons_with_team", "coach_seasons_total", "coach_win_%", "coach_playoff_wins", "coach_awards",
]

df = cd.load_team_seasons()
known = cd.valid_target_seasons(df, TARGET)
YEARS = [y for y in DEVELOPMENT if y in known]

ALGORITHMS = {
    "Logistic regression": (0.1, True, ("C", [0.01, 0.1, 1, 10]), lambda v, w: LogisticRegression(C = v, class_weight = "balanced" if w else None, max_iter = 5000)),
    "kNN": (25, True, ("k", [5, 15, 25, 60]), lambda v, w: KNeighborsClassifier(n_neighbors = v)),
    "Decision tree": (3, False, ("max_depth", [2, 3, 5, 8]), lambda v, w: DecisionTreeClassifier(max_depth = v, class_weight = "balanced" if w else None, random_state = 0)),
    "Random forest": (10, False, ("min_samples_leaf", [1, 5, 10, 20]), lambda v, w: RandomForestClassifier(n_estimators = 200, min_samples_leaf = v, class_weight = "balanced" if w else None, random_state = 0, n_jobs = -1)),
    "Gradient boosting": (100, False, ("n_estimators", [50, 100, 200, 400]), lambda v, w: GradientBoostingClassifier(n_estimators = v, max_depth = 2, learning_rate = 0.05, random_state = 0)),
}


def make(name, value, balance = "class weights", impute = "median"):
    _, scale, _, factory = ALGORITHMS[name]
    est = factory(value, balance == "class weights")
    if balance in ("under", "over", "smote"):
        est = cm.Resampled(est, method = balance)
    return cm.pipeline(est, scale = scale, impute = impute)


def outliers(train, share = 0.05):
    z = cm.pipeline(IsolationForest(n_estimators = 200, contamination = share, random_state = 0)).fit(train[FEATURES]).predict(train[FEATURES])
    return pd.Series(z == -1, index = train.index)


def fit(model, X, y, name, balance):
    if name == "Gradient boosting" and balance == "class weights":
        return model.fit(X, y, **{model.steps[-1][0] + "__sample_weight": compute_sample_weight("balanced", y)})
    return model.fit(X, y)


def evaluate(name, value, balance = "class weights", impute = "median", drop_outliers = False):
    rows = []
    for year in YEARS:
        train = cm.training_seasons(df, known, year, WINDOW, target = TARGET)
        if drop_outliers:
            train = train[~outliers(train)]
        test = df[df["year"] == year]
        y = train[TARGET].astype(int)
        k = round(y.mean() * len(test))
        m = make(name, value, balance, impute)
        with cm.Timer() as t_fit:
            fit(m, train[FEATURES], y, name, balance)
        with cm.Timer() as t_pred:
            prob = cm.score(m, test[FEATURES])
        s = cmet.classification(test[TARGET].astype(int), cmet.top_k(prob, k), prob)
        s["training_auc"] = cmet.classification(y, cmet.top_k(cm.score(m, train[FEATURES]), k), cm.score(m, train[FEATURES]))["auc"]
        rows.append({"test_season": year, **s, "fit_seconds": t_fit.seconds, "predict_seconds": t_pred.seconds})
    return pd.DataFrame(rows)


def pooled(per):
    tp, fp, fn = per["tp"].sum(), per["fp"].sum(), per["fn"].sum()
    return {"auc": per["auc"].mean(), "auc_std": per["auc"].std(), "training_auc": per["training_auc"].mean(), "average_precision": per["average_precision"].mean(), "precision": tp / (tp + fp) if tp + fp else 0, "recall": tp / (tp + fn) if tp + fn else 0, "f1": 2 * tp / (2 * tp + fp + fn), "seasons_auc_above_0.5": int((per["auc"] > 0.5).sum()), "fit_ms": 1000 * per["fit_seconds"].mean(), "predict_ms": 1000 * per["predict_seconds"].mean()}


if __name__ == "__main__":
    title("Task (b): comparisons on the development seasons 1995-2003")

    section("1. Algorithms (9 training seasons, class weights as in the git version, each algorithm at the best value of its hyper-parameter)")
    by_value = pd.DataFrame([{"algorithm": name, "parameter": param, "value": v, "git_setting": v == git, **pooled(evaluate(name, v))} for name, (git, _, (param, values), _) in ALGORITHMS.items() for v in values])
    by_value.round(4).to_csv(OUT / "algorithms_by_parameter.csv", index = False)
    real = [df[df["year"] == y][TARGET].astype(int) for y in YEARS]
    changes, teams = sum(r.sum() for r in real), sum(len(r) for r in real)
    ks = [round(cm.training_seasons(df, known, y, WINDOW, target = TARGET)[TARGET].astype(int).mean() * len(df[df["year"] == y])) for y in YEARS]
    random_tp = sum(k * r.sum() / len(r) for k, r in zip(ks, real))
    baselines = pd.DataFrame([{"algorithm": "Baseline: k random teams", "auc": 0.5, "precision": random_tp / sum(ks), "recall": random_tp / changes, "f1": 2 * random_tp / (sum(ks) + changes)}, {"algorithm": "Baseline: every team changes", "auc": 0.5, "precision": changes / teams, "recall": 1.0, "f1": 2 * changes / (teams + changes)}, {"algorithm": "Baseline: no team changes", "auc": 0.5, "precision": 0.0, "recall": 0.0, "f1": 0.0}]).set_index("algorithm")
    best = by_value.loc[by_value.groupby("algorithm")["auc"].idxmax()].set_index("algorithm")
    best["auc_with_git_setting"] = by_value[by_value["git_setting"]].set_index("algorithm")["auc"]
    summary = pd.concat([best[["parameter", "value", "auc", "auc_std", "auc_with_git_setting", "average_precision", "precision", "recall", "f1", "seasons_auc_above_0.5", "fit_ms", "predict_ms"]].sort_values("auc", ascending = False), baselines])
    summary.round(4).to_csv(OUT / "algorithms_summary.csv")
    print(f"{len(YEARS)} seasons, {changes} changes. AUC (0.5 = random) and average precision: means over the seasons; precision, recall and F1 of the top k teams: from the counts of all the seasons")
    print(summary.round(3).to_string())

    chosen = summary["auc"].idxmax()
    value = next(v for v in ALGORITHMS[chosen][2][1] if v == summary.loc[chosen, "value"])
    print(f"-> Best AUC: {chosen} ({ALGORITHMS[chosen][2][0]} {value}, AUC {summary.loc[chosen, 'auc']:.3f}). 'Every team changes' has a higher F1 than most models, which is why F1 cannot choose the model.")
    
    
    fig, axes = plt.subplots(1, 2, figsize = (16, 5.5))
    s1 = summary.dropna(subset = ["auc_std"])
    axes[0].barh(s1.index, s1["auc"], xerr = s1["auc_std"], color = ["#C44E52" if a == chosen else "#4C72B0" for a in s1.index])
    axes[0].axvline(0.5, color = "k", ls = "--", lw = 1, label = "random teams")
    axes[0].invert_yaxis()
    axes[0].set(xlabel = "AUC (bar = std over the seasons)", title = "classifiers on 1995-2003, best value of each (higher is better)", xlim = (0.3, 0.8))
    axes[0].legend()
    axes[1].scatter(s1["fit_ms"], s1["auc"])
    for a, r in s1.iterrows():
        axes[1].annotate(a, (r["fit_ms"], r["auc"]), fontsize = 8, xytext = (4, 2), textcoords = "offset points")
    axes[1].set(xscale = "symlog", xlabel = "fit time per season (ms, log scale)", ylabel = "AUC", title = "AUC vs training time")
    cp.save_fig(OUT / "algorithms.png")


    section("2. Algorithm behaviour: training vs validation AUC for each value of the hyper-parameter")
    print(by_value[["algorithm", "parameter", "value", "training_auc", "auc"]].rename(columns = {"auc": "validation_auc"}).round(3).to_string(index = False))
    fig, axes = plt.subplots(1, 5, figsize = (22, 4.5))
    for ax, name in zip(axes, ALGORITHMS):
        c = by_value[by_value["algorithm"] == name]
        x = range(len(c))
        ax.plot(x, c["training_auc"], marker = "o", label = "training seasons")
        ax.plot(x, c["auc"], marker = "o", label = "predicted season")
        ax.axhline(0.5, color = "grey", ls = ":", lw = 1)
        ax.set_xticks(list(x), [f"{v:g}" for v in c["value"]])
        ax.set(title = name, xlabel = c["parameter"].iloc[0], ylabel = "AUC")
    axes[0].legend()
    plt.suptitle("effect of the main hyper-parameter: training AUC near 1 with a much lower validation AUC = over-fitting [slides 06, bias-variance trade-off]")
    cp.save_fig(OUT / "validation_curves.png", tight = True)
    print("-> Where the training AUC is close to 1 and the validation AUC much lower, the model over-fits (deep trees, small leaves, small k, many iterations, large C).")

    section("3. Imbalanced data (resampling only the training rows)")
    imb = pd.DataFrame({b: pooled(evaluate(chosen, value, balance = b)) for b in ["none", "class weights", "under", "over", "smote"]}).T
    imb.round(4).to_csv(OUT / "imbalance_study.csv")
    print(imb[["auc", "auc_std", "average_precision", "f1", "seasons_auc_above_0.5"]].round(3).to_string())

    section("4. Missing values: three imputers")
    imp = pd.DataFrame({i: pooled(evaluate(chosen, value, impute = i)) for i in ["median", "knn", "iterative"]}).T
    imp.round(4).to_csv(OUT / "imputation_study.csv")
    print(imp[["auc", "auc_std", "average_precision", "f1"]].round(3).to_string())

    section("5. Outliers: remove the 5% most unusual training team-seasons")
    out = pd.DataFrame({"all training rows": pooled(evaluate(chosen, value)), "5% outliers removed": pooled(evaluate(chosen, value, drop_outliers = True))}).T
    out.round(4).to_csv(OUT / "outlier_study.csv")
    print(out[["auc", "auc_std", "average_precision", "f1"]].round(3).to_string())

    section("6. The treatments that raised the AUC, together")
    pick_balance, pick_impute, pick_drop = imb["auc"].idxmax(), imp["auc"].idxmax(), out["auc"].idxmax() == "5% outliers removed"
    together = pd.DataFrame({"chosen algorithm, class weights, median, all rows": pooled(evaluate(chosen, value)), f"{pick_balance}, {pick_impute}, outliers {'removed' if pick_drop else 'kept'}": pooled(evaluate(chosen, value, balance = pick_balance, impute = pick_impute, drop_outliers = pick_drop))}).T
    together.round(4).to_csv(OUT / "treatments_together.csv")
    print(together[["auc", "auc_std", "average_precision", "f1", "seasons_auc_above_0.5"]].round(3).to_string())
    print("-> predict_b.py uses the algorithm of section 1 and these treatments if together they raise the AUC; otherwise the simple version.")
    print(f"Saved in {cd.rel(OUT)}/")
