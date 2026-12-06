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
from utils.separators import section, title, nl

warnings.filterwarnings("ignore")
cp.set_theme()
pd.set_option("display.width", 220)

title("Task B model comparison")

OUT = cd.out_dir("model_evaluation", "compare_b")
WINDOW = 9
DEVELOPMENT = cm.DEVELOPMENT_YEARS
TARGET = "coach_changed_in_season"
BASELINE = "Baseline (k random teams)"

df = cd.load_team_seasons()
FEATURES = cd.team_candidates(df)

known = cd.valid_target_seasons(df, TARGET)
YEARS = [y for y in DEVELOPMENT if y in known]

ALGORITHMS = {
    "Logistic regression": (0.1, True, ("C", [0.01, 0.1, 1, 10]), lambda v, w: LogisticRegression(C = v, class_weight = "balanced" if w else None, max_iter = 5000)),
    "kNN": (25, True, ("k", [5, 15, 25, 60]), lambda v, w: KNeighborsClassifier(n_neighbors = v)),
    "Decision tree": (3, False, ("max_depth", [2, 3, 5, 8]), lambda v, w: DecisionTreeClassifier(max_depth = v, class_weight = "balanced" if w else None, random_state = 0)),
    "Random forest": (10, False, ("min_samples_leaf", [1, 5, 10, 20]), lambda v, w: RandomForestClassifier(n_estimators = 200, min_samples_leaf = v, class_weight = "balanced" if w else None, random_state = 0, n_jobs = -1)),
    "Gradient boosting": (100, False, ("n_estimators", [50, 100, 200, 400]), lambda v, w: GradientBoostingClassifier(n_estimators = v, max_depth = 2, learning_rate = 0.05, random_state = 0)),
}
IMPUTERS = ["median", "knn", "iterative"]
BALANCES = ["none", "class weights", "under", "over", "smote"]


def make(name, value, balance = "class weights", impute = "median"):
    _, scale, _, factory = ALGORITHMS[name]
    est = factory(value, balance == "class weights")
    if balance in ("under", "over", "smote"):
        est = cm.Resampled(est, method = balance)
    return cm.pipeline(est, scale = scale, impute = impute)

def outliers(train, share = 0.05):
    flags = cm.pipeline(IsolationForest(n_estimators = 200, contamination = share, random_state = 0)).fit(train[FEATURES]).predict(train[FEATURES])
    return pd.Series(flags == -1, index = train.index)

def fit(model, X, y, name, balance):
    if name == "Gradient boosting" and balance == "class weights":
        return model.fit(X, y, **{model.steps[-1][0] + "__sample_weight": compute_sample_weight("balanced", y)})
    return model.fit(X, y)

def evaluate(name, value, balance = "class weights", impute = "median", drop_outliers = False):
    rows = []
    for year in YEARS:
        train, test = cm.training_seasons(df, known, year, WINDOW, target = TARGET), df[df["year"] == year]
        if drop_outliers:
            train = train[~outliers(train)]
        y = train[TARGET].astype(int)
        k = round(y.mean() * len(test))
        m = make(name, value, balance, impute)
        with cm.Timer() as t_fit:
            fit(m, train[FEATURES], y, name, balance)
        with cm.Timer() as t_pred:
            prob = cm.score(m, test[FEATURES])
        s = cmet.classification(test[TARGET].astype(int), cmet.top_k(prob, k), prob)
        fitted = cm.score(m, train[FEATURES])
        s["training_auc"] = cmet.classification(y, cmet.top_k(fitted, k), fitted)["auc"]
        rows.append({"test_season": year, **s, "better_than_baseline": s["auc"] > 0.5, "fit_seconds": t_fit.seconds, "predict_seconds": t_pred.seconds})
    return pd.DataFrame(rows)

def summarize(per):
    tp, fp, fn = per["tp"].sum(), per["fp"].sum(), per["fn"].sum()
    return {"auc": per["auc"].mean(), "auc_std": per["auc"].std(), "training_auc": per["training_auc"].mean(), "average_precision": per["average_precision"].mean(), "precision": tp / (tp + fp) if tp + fp else 0, "recall": tp / (tp + fn) if tp + fn else 0, "f1": 2 * tp / (2 * tp + fp + fn), "seasons_better_than_baseline": int(per["better_than_baseline"].sum()), "fit_ms": 1000 * per["fit_seconds"].mean(), "predict_ms": 1000 * per["predict_seconds"].mean()}

def hidden_values_error(kind, share = 0.10):
    rng = np.random.default_rng(0)
    errors = []
    for year in YEARS:
        X = cm.training_seasons(df, known, year, WINDOW, target = TARGET)[FEATURES].astype(float).to_numpy()
        X = X[:, ~np.all(np.isnan(X), axis = 0)]
        std = np.nanstd(X, axis = 0)
        hide = (rng.random(X.shape) < share) & ~np.isnan(X)
        X_hidden = X.copy()
        X_hidden[hide] = np.nan
        filled = cm.make_miss_vals_filler(kind).fit_transform(X_hidden)
        errors.append((np.abs(filled - X)[hide] / np.broadcast_to(std, X.shape)[hide]).mean())
    return {"hidden_values_error_mean": np.mean(errors), "hidden_values_error_std": np.std(errors, ddof = 1)}


if __name__ == "__main__":
    section(f"1. Algorithms: each one with 4 values of its main hyper-parameter, with fit and predict times, development seasons {DEVELOPMENT[0]}-{DEVELOPMENT[-1]}")
    runs = {(name, v): evaluate(name, v) for name, (_, _, (_, values), _) in ALGORITHMS.items() for v in values}
    by_value = pd.DataFrame([{"algorithm": name, "parameter": ALGORITHMS[name][2][0], "value": v, "git_setting": v == ALGORITHMS[name][0], **summarize(per)} for (name, v), per in runs.items()])
    by_value.round(4).to_csv(OUT / "algorithms_by_parameter.csv", index = False)
    real = [df[df["year"] == y][TARGET].astype(int) for y in YEARS]
    changes, teams = sum(r.sum() for r in real), sum(len(r) for r in real)
    ks = [round(cm.training_seasons(df, known, y, WINDOW, target = TARGET)[TARGET].astype(int).mean() * len(df[df["year"] == y])) for y in YEARS]
    random_tp = sum(k * r.sum() / len(r) for k, r in zip(ks, real))
    baselines = pd.DataFrame([{"algorithm": BASELINE, "auc": 0.5, "precision": random_tp / sum(ks), "recall": random_tp / changes, "f1": 2 * random_tp / (sum(ks) + changes)}, {"algorithm": "Baseline (every team changes)", "auc": 0.5, "precision": changes / teams, "recall": 1.0, "f1": 2 * changes / (teams + changes)}, {"algorithm": "Baseline (no team changes)", "auc": 0.5, "precision": 0.0, "recall": 0.0, "f1": 0.0}]).set_index("algorithm")
    best = by_value.loc[by_value.groupby("algorithm", sort = False)["auc"].idxmax()].set_index("algorithm")
    best_value = {name: next(v for v in ALGORITHMS[name][2][1] if v == best.loc[name, "value"]) for name in ALGORITHMS}
    best["auc_with_git_setting"] = by_value[by_value["git_setting"]].set_index("algorithm")["auc"]
    summary = pd.concat([best[["parameter", "value", "auc", "auc_std", "auc_with_git_setting", "training_auc", "average_precision", "precision", "recall", "f1", "seasons_better_than_baseline", "fit_ms", "predict_ms"]].sort_values("auc", ascending = False), baselines])
    summary.round(4).to_csv(OUT / "algorithms_summary.csv")
    per_season = pd.concat([runs[(name, best_value[name])][["test_season", "auc", "average_precision", "f1"]].assign(algorithm = name) for name in ALGORITHMS] + [pd.DataFrame({"test_season": YEARS, "auc": 0.5, "algorithm": BASELINE})])
    per_season[["algorithm", "test_season", "auc", "average_precision", "f1"]].round(4).to_csv(OUT / "algorithms_per_season.csv", index = False)
    print(f"{len(YEARS)} seasons, {changes} changes. AUC (0.5 = random) and average precision: means over the seasons; precision, recall and F1 of the top k teams: from the counts of all the seasons")
    print(summary.round(3).to_string())
    models = summary.dropna(subset = ["auc_std"])
    chosen, second = models.index[0], models.index[1]
    value = best_value[chosen]
    gap = models.loc[chosen, "auc"] - models.loc[second, "auc"]
    print(f"--> Highest AUC: {chosen} ({ALGORITHMS[chosen][2][0]} {value}, AUC {summary.loc[chosen, 'auc']:.3f}); the gap to {second} ({gap:.3f}) is {'smaller' if gap < models.loc[chosen, 'auc_std'] else 'larger'} than the variation between seasons (auc_std {models.loc[chosen, 'auc_std']:.3f}). 'Every team changes' has a higher F1 than {(models['f1'] < summary.loc['Baseline (every team changes)', 'f1']).sum()} of the {len(models)} models: F1 rewards predicting a change for every team, so it does not choose the model.")

    fig, axes = plt.subplots(1, 2, figsize = (16, 5.5))
    axes[0].barh(models.index, models["auc"], xerr = models["auc_std"], color = ["#C44E52" if a == chosen else "#4C72B0" for a in models.index])
    axes[0].axvline(0.5, color = "k", ls = "--", lw = 1, label = BASELINE)
    axes[0].invert_yaxis()
    axes[0].set(xlabel = "AUC (bar = std over the seasons)", title = f"classifiers on {DEVELOPMENT[0]}-{DEVELOPMENT[-1]}, best value of each (higher is better)", xlim = (0.3, 0.8))
    axes[0].legend()
    axes[1].scatter(models["fit_ms"], models["auc"])
    for a, r in models.iterrows():
        axes[1].annotate(a, (r["fit_ms"], r["auc"]), fontsize = 8, xytext = (4, 2), textcoords = "offset points")
    axes[1].set(xscale = "symlog", xlabel = "fit time per season (ms, log scale)", ylabel = "AUC", title = "AUC vs training time")
    cp.save_fig(OUT / "algorithms.png")
    nl()

    section("2. Algorithm behavior: training vs validation AUC for each value of the hyper-parameter")
    print(by_value[["algorithm", "parameter", "value", "training_auc", "auc"]].rename(columns = {"auc": "validation_auc"}).round(3).to_string(index = False))
    fig, axes = plt.subplots(1, 5, figsize = (22, 4.5))
    for ax, name in zip(axes, ALGORITHMS):
        c = by_value[by_value["algorithm"] == name]
        x = range(len(c))
        ax.plot(x, c["training_auc"], marker = "o", label = "AUC on the training seasons")
        ax.plot(x, c["auc"], marker = "o", label = "AUC on the predicted season")
        ax.axhline(0.5, color = "gray", ls = ":", lw = 1)
        ax.set_xticks(list(x), [f"{v:g}" for v in c["value"]])
        ax.set(title = name, xlabel = c["parameter"].iloc[0], ylabel = "AUC")
    axes[0].legend()
    plt.suptitle("effect of the main hyper-parameter: training AUC near 1 with a much lower validation AUC = over-fitting")
    cp.save_fig(OUT / "validation_curves.png", tight = True)
    print("--> Where the training AUC is close to 1 and the validation AUC much lower, the model over-fits (deep trees, small leaves, small k, many iterations, large C); where both are low, it under-fits.")
    nl()

    section(f"3. Missing values: error filling hidden values (in std of the feature) and effect on {chosen} ({ALGORITHMS[chosen][2][0]} {value})")
    imp = pd.DataFrame({kind: {**hidden_values_error(kind), **summarize(evaluate(chosen, value, impute = kind))} for kind in IMPUTERS}).T
    imp.round(4).to_csv(OUT / "imputation_study.csv")
    print(imp[["hidden_values_error_mean", "hidden_values_error_std", "auc", "auc_std", "average_precision", "f1", "seasons_better_than_baseline"]].round(3).to_string())
    print(f"--> Lowest error on the hidden values: {imp['hidden_values_error_mean'].astype(float).idxmin()}; highest AUC: {imp['auc'].astype(float).idxmax()}.")
    nl()

    section("4. Outliers: remove the 5% most unusual training team-seasons (Isolation Forest)")
    out = pd.DataFrame({"all training rows": summarize(evaluate(chosen, value)), "5% outliers removed": summarize(evaluate(chosen, value, drop_outliers = True))}).T
    out.round(4).to_csv(OUT / "outlier_study.csv")
    print(out[["auc", "auc_std", "average_precision", "f1", "seasons_better_than_baseline"]].round(3).to_string())
    print(f"--> Removing the outliers {'raises' if out.loc['5% outliers removed', 'auc'] > out.loc['all training rows', 'auc'] else 'does not raise'} the AUC ({out.loc['5% outliers removed', 'auc']:.3f} vs {out.loc['all training rows', 'auc']:.3f}).")
    nl()

    section("5. Imbalanced data: resampling only the training rows")
    imb = pd.DataFrame({b: summarize(evaluate(chosen, value, balance = b)) for b in BALANCES}).T
    imb.round(4).to_csv(OUT / "imbalance_study.csv")
    print(imb[["auc", "auc_std", "average_precision", "f1", "seasons_better_than_baseline"]].round(3).to_string())
    print(f"--> Highest AUC: {imb['auc'].astype(float).idxmax()} ({imb['auc'].max():.3f} vs {imb.loc['class weights', 'auc']:.3f} with class weights).")
    nl()

    section("6. The treatments that raised the AUC, together")
    pick_balance, pick_impute, pick_drop = imb["auc"].astype(float).idxmax(), imp["auc"].astype(float).idxmax(), out["auc"].astype(float).idxmax() == "5% outliers removed"
    simple, combined = f"{chosen}, class weights, median, all rows", f"{chosen}, {pick_balance}, {pick_impute}, outliers {'removed' if pick_drop else 'kept'}"
    together = pd.DataFrame({simple: summarize(evaluate(chosen, value)), combined: summarize(evaluate(chosen, value, balance = pick_balance, impute = pick_impute, drop_outliers = pick_drop))}).T
    together.round(4).to_csv(OUT / "treatments_together.csv")
    print(together[["auc", "auc_std", "average_precision", "f1", "seasons_better_than_baseline"]].round(3).to_string())
    print(f"--> Together the treatments {'raise' if together.loc[combined, 'auc'] > together.loc[simple, 'auc'] else 'do not raise'} the AUC ({together.loc[combined, 'auc']:.3f} vs {together.loc[simple, 'auc']:.3f}); predict_b.py should use them only if they do.")
    print(f"Saved in {cd.rel(OUT)}/")
    nl()
    