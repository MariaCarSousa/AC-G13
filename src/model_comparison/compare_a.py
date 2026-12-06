import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

from utils import common_data_funcs as cd
from utils import common_metric_funcs as cmet
from utils import common_model_funcs as cm
from utils import common_plot_funcs as cp
from utils.separators import section, title, nl

warnings.filterwarnings("ignore")
cp.set_theme()
pd.set_option("display.width", 220)

title("Task A model comparison")

OUT = cd.out_dir("model_evaluation", "compare_a")
WINDOW = 9
DEVELOPMENT = cm.DEVELOPMENT_YEARS
TARGET = "points_%"
BASELINE = "Baseline (last season's points %)"

df = cd.load_team_seasons()
FEATURES = cd.team_candidates(df)

known = cd.valid_target_seasons(df, TARGET)
YEARS = [y for y in DEVELOPMENT if y in known]
ALL_YEARS = [y for y in known[WINDOW:] if y <= DEVELOPMENT[-1]]

FOREST_ATTRIBUTES = "sqrt"
ALGORITHMS = {
    "Ridge": (1, True, ("alpha", [0.1, 1, 10, 100, 1000]), lambda v: Ridge(alpha = v)),
    "kNN": (15, True, ("k", [5, 15, 30, 60]), lambda v: KNeighborsRegressor(n_neighbors = v)),
    "Decision tree": (4, False, ("max_depth", [2, 4, 6, 10]), lambda v: DecisionTreeRegressor(max_depth = v, random_state = 0)),
    "Random forest": (5, False, ("min_samples_leaf", [1, 5, 20, 50]), lambda v, a = FOREST_ATTRIBUTES: RandomForestRegressor(n_estimators = 200, min_samples_leaf = v, max_features = a, random_state = 0, n_jobs = -1)),
    "Gradient boosting": (200, False, ("n_estimators", [50, 100, 200, 400]), lambda v: GradientBoostingRegressor(n_estimators = v, max_depth = 2, learning_rate = 0.05, random_state = 0)),
}
IMPUTERS = ["median", "knn", "iterative"]


def make(name, value, impute = "median", attributes = None):
    _, scale, _, factory = ALGORITHMS[name]
    return cm.pipeline(factory(value) if attributes is None else factory(value, attributes), scale = scale, impute = impute)

def outliers(train, share = 0.05):
    flags = cm.pipeline(IsolationForest(n_estimators = 200, contamination = share, random_state = 0)).fit(train[FEATURES]).predict(train[FEATURES])
    return pd.Series(flags == -1, index = train.index)

def baseline(test, train):
    return test["last_season_points_%"].fillna(train[TARGET].mean())

def scores(test, pred):
    return {"mae": cmet.standings_mae(test, pred), "rank_error": cmet.rank_error(test, pred), "spearman": cmet.spearman_by_group(test, pred)}

def evaluate(name, value, impute = "median", drop_outliers = False, weight = 1, years = YEARS, attributes = None):
    rows = []
    for year in years:
        train, test = cm.training_seasons(df, known, year, WINDOW, target = TARGET), df[df["year"] == year]
        if drop_outliers:
            train = train[~outliers(train)]
        m = make(name, value, impute, attributes)
        with cm.Timer() as t_fit:
            m.fit(train[FEATURES], train[TARGET])
        with cm.Timer() as t_pred:
            pred = pd.Series(m.predict(test[FEATURES]), index = test.index)
        base = baseline(test, train)
        s = scores(test, weight * pred + (1 - weight) * base)
        fitted = pd.Series(m.predict(train[FEATURES]), index = train.index)
        rows.append({"test_season": year, **s, "training_mae": cmet.standings_mae(train, fitted), "better_than_baseline": s["mae"] < cmet.standings_mae(test, base), "fit_seconds": t_fit.seconds, "predict_seconds": t_pred.seconds})
    return pd.DataFrame(rows)

def baseline_seasons(years = YEARS):
    rows = []
    for year in years:
        train, test = cm.training_seasons(df, known, year, WINDOW, target = TARGET), df[df["year"] == year]
        rows.append({"test_season": year, **scores(test, baseline(test, train))})
    return pd.DataFrame(rows)

def summarize(per):
    return {"mae": per["mae"].mean(), "mae_std": per["mae"].std(), "training_mae": per["training_mae"].mean(), "rank_error": per["rank_error"].mean(), "spearman": per["spearman"].mean(), "seasons_better_than_baseline": int(per["better_than_baseline"].sum()), "fit_ms": 1000 * per["fit_seconds"].mean(), "predict_ms": 1000 * per["predict_seconds"].mean()}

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
    section(f"1. Algorithms: each one with 4 values of its main hyper-parameter (Ridge 5), with fit and predict times, development seasons {DEVELOPMENT[0]}-{DEVELOPMENT[-1]}")
    runs = {(name, v): evaluate(name, v) for name, (_, _, (_, values), _) in ALGORITHMS.items() for v in values}
    by_value = pd.DataFrame([{"algorithm": name, "parameter": ALGORITHMS[name][2][0], "value": v, "git_setting": v == ALGORITHMS[name][0], **summarize(per)} for (name, v), per in runs.items()])
    by_value.round(4).to_csv(OUT / "algorithms_by_parameter.csv", index = False)
    base = baseline_seasons()
    best = by_value.loc[by_value.groupby("algorithm", sort = False)["mae"].idxmin()].set_index("algorithm")
    best_value = {name: next(v for v in ALGORITHMS[name][2][1] if v == best.loc[name, "value"]) for name in ALGORITHMS}
    best["mae_with_git_setting"] = by_value[by_value["git_setting"]].set_index("algorithm")["mae"]
    summary = best[["parameter", "value", "mae", "mae_std", "mae_with_git_setting", "training_mae", "rank_error", "spearman", "seasons_better_than_baseline", "fit_ms", "predict_ms"]].sort_values("mae")
    summary.loc[BASELINE, ["mae", "mae_std", "rank_error", "spearman"]] = [base["mae"].mean(), base["mae"].std(), base["rank_error"].mean(), base["spearman"].mean()]
    summary.round(4).to_csv(OUT / "algorithms_summary.csv")
    per_season = pd.concat([runs[(name, best_value[name])][["test_season", "mae", "rank_error", "spearman"]].assign(algorithm = name) for name in ALGORITHMS] + [base.assign(algorithm = BASELINE)])
    per_season[["algorithm", "test_season", "mae", "rank_error", "spearman"]].round(4).to_csv(OUT / "algorithms_per_season.csv", index = False)
    print(f"{len(YEARS)} seasons; MAE in standings points per team and rank error (0 to 1), lower is better; Spearman, higher is better")
    print(summary.round(3).to_string())
    models = summary.drop(index = BASELINE)
    chosen, second = models.index[0], models.index[1]
    value = best_value[chosen]
    gap = models.loc[second, "mae"] - models.loc[chosen, "mae"]
    print(f"--> Lowest MAE: {chosen} ({ALGORITHMS[chosen][2][0]} {value}, {summary.loc[chosen, 'mae']:.2f} points per team); the gap to {second} ({gap:.2f}) is {'smaller' if gap < models.loc[chosen, 'mae_std'] else 'larger'} than the variation between seasons (mae_std {models.loc[chosen, 'mae_std']:.2f}).")

    fig, axes = plt.subplots(1, 2, figsize = (16, 5.5))
    axes[0].barh(summary.index, summary["mae"], xerr = summary["mae_std"], color = ["#8C8C8C" if a == BASELINE else "#C44E52" if a == chosen else "#4C72B0" for a in summary.index])
    axes[0].invert_yaxis()
    axes[0].set(xlabel = "MAE (standings points per team; bar = std over the seasons)", title = f"regressors on {DEVELOPMENT[0]}-{DEVELOPMENT[-1]}, best value of each (lower is better)")
    axes[0].set_xlim(left = summary["mae"].min() * 0.7)
    axes[1].scatter(models["fit_ms"], models["mae"])
    for a, r in models.iterrows():
        axes[1].annotate(a, (r["fit_ms"], r["mae"]), fontsize = 8, xytext = (4, 2), textcoords = "offset points")
    axes[1].set(xscale = "symlog", xlabel = "fit time per season (ms, log scale)", ylabel = "MAE", title = "error vs training time")
    cp.save_fig(OUT / "algorithms.png")
    nl()

    section("2. Algorithm behavior: training vs validation MAE for each value of the hyper-parameter")
    print(by_value[["algorithm", "parameter", "value", "training_mae", "mae"]].rename(columns = {"mae": "validation_mae"}).round(3).to_string(index = False))
    fig, axes = plt.subplots(1, 5, figsize = (22, 4.5))
    for ax, name in zip(axes, ALGORITHMS):
        c = by_value[by_value["algorithm"] == name]
        x = range(len(c))
        ax.plot(x, c["training_mae"], marker = "o", label = "error on the training seasons")
        ax.plot(x, c["mae"], marker = "o", label = "error on the predicted season")
        ax.set_xticks(list(x), [f"{v:g}" for v in c["value"]])
        ax.set(title = name, xlabel = c["parameter"].iloc[0], ylabel = "MAE")
    axes[0].legend()
    plt.suptitle("effect of the main hyper-parameter: a big gap between the two lines = over-fitting")
    cp.save_fig(OUT / "validation_curves.png", tight = True)
    print("--> Where the training error is much lower than the validation error, the model over-fits (deep trees, small leaves, small k, many iterations, small alpha); where both are high, it under-fits.")
    nl()

    section(f"3. Missing values: error filling hidden values (in std of the feature) and effect on {chosen} ({ALGORITHMS[chosen][2][0]} {value})")
    imp = pd.DataFrame({kind: {**hidden_values_error(kind), **summarize(evaluate(chosen, value, impute = kind))} for kind in IMPUTERS}).T
    imp.round(4).to_csv(OUT / "imputation_study.csv")
    print(imp[["hidden_values_error_mean", "hidden_values_error_std", "mae", "mae_std", "rank_error", "spearman", "seasons_better_than_baseline"]].round(3).to_string())
    print(f"--> Lowest error on the hidden values: {imp['hidden_values_error_mean'].astype(float).idxmin()}; lowest MAE: {imp['mae'].astype(float).idxmin()}.")
    nl()

    section("4. Outliers: remove the 5% most unusual training team-seasons (Isolation Forest)")
    out = pd.DataFrame({"all training rows": summarize(evaluate(chosen, value)), "5% outliers removed": summarize(evaluate(chosen, value, drop_outliers = True))}).T
    out.round(4).to_csv(OUT / "outlier_study.csv")
    print(out[["mae", "mae_std", "rank_error", "spearman", "seasons_better_than_baseline"]].round(3).to_string())
    print(f"--> Removing the outliers {'lowers' if out.loc['5% outliers removed', 'mae'] < out.loc['all training rows', 'mae'] else 'does not lower'} the MAE ({out.loc['5% outliers removed', 'mae']:.2f} vs {out.loc['all training rows', 'mae']:.2f}).")
    nl()

    section(f"5. Combining {chosen} with the baseline: prediction = w x model + (1 - w) x last season's points %")
    WEIGHTS = [0, 0.25, 0.5, 0.75, 1]
    blend = pd.DataFrame({w: summarize(evaluate(chosen, value, weight = w)) for w in WEIGHTS}).T.rename_axis("weight_of_model")
    blend.round(4).to_csv(OUT / "blend_study.csv")
    print(blend[["mae", "mae_std", "rank_error", "spearman", "seasons_better_than_baseline"]].round(3).to_string())
    best_w = blend["mae"].astype(float).idxmin()
    print(f"--> Lowest MAE with weight {best_w:g} on the model ({blend.loc[best_w, 'mae']:.2f} vs {blend.loc[1, 'mae']:.2f} for the model alone).")
    nl()

    section("6. The treatments that lowered the MAE, together")
    pick_impute, pick_drop = imp["mae"].astype(float).idxmin(), out["mae"].astype(float).idxmin() == "5% outliers removed"
    simple, combined = f"{chosen}, median, all rows, model alone", f"{chosen}, {pick_impute}, outliers {'removed' if pick_drop else 'kept'}, weight {best_w:g}"
    together = pd.DataFrame({simple: summarize(evaluate(chosen, value)), combined: summarize(evaluate(chosen, value, impute = pick_impute, drop_outliers = pick_drop, weight = best_w))}).T
    together.round(4).to_csv(OUT / "treatments_together.csv")
    print(together[["mae", "mae_std", "rank_error", "spearman", "seasons_better_than_baseline"]].round(3).to_string())
    print(f"--> Together the treatments {'lower' if together.loc[combined, 'mae'] < together.loc[simple, 'mae'] else 'do not lower'} the MAE ({together.loc[combined, 'mae']:.2f} vs {together.loc[simple, 'mae']:.2f}); predict_a.py should use them only if they do.")
    nl()

    section(f"7. Each era on its own: each algorithm at its best value, seasons {ALL_YEARS[0]}-{ALL_YEARS[-1]}")
    eras_runs = {name: evaluate(name, best_value[name], years = ALL_YEARS) for name in ALGORITHMS}
    eras_runs[BASELINE] = baseline_seasons(ALL_YEARS)
    by_year = pd.DataFrame({name: per.set_index("test_season")["rank_error"] for name, per in eras_runs.items()})
    by_year.round(4).to_csv(OUT / "rank_error_per_season.csv", index_label = "test_season")
    eras = {f"all seasons ({ALL_YEARS[0]}-{ALL_YEARS[-1]})": ALL_YEARS, f"{ALL_YEARS[0]}-1966 (before the 1967 expansion)": range(ALL_YEARS[0], 1967), "1967-1994": range(1967, 1995), f"{DEVELOPMENT[0]}-{DEVELOPMENT[-1]} (development seasons)": DEVELOPMENT}
    rows = []
    for era, years in eras.items():
        part = pd.concat([per[per["test_season"].isin(years)].assign(algorithm = name) for name, per in eras_runs.items()])
        summary_era = part.groupby("algorithm")[["mae", "rank_error", "spearman"]].mean()
        summary_era["seasons_better_than_baseline"] = part.groupby("algorithm")["better_than_baseline"].sum().astype(int)
        summary_era = summary_era.sort_values("mae")
        rows.append(summary_era.assign(era = era).reset_index())
        print(f"{era}, {sum(y in years for y in ALL_YEARS)} seasons:")
        print(summary_era.round(3).to_string())
        nl()
    pd.concat(rows)[["era", "algorithm", "mae", "rank_error", "spearman", "seasons_better_than_baseline"]].round(4).to_csv(OUT / "eras_summary.csv", index = False)
    by_year.plot(figsize = (10, 5))
    plt.ylabel("mean rank error (0 to 1)")
    plt.title(f"Task (a): rank error per season (up to {DEVELOPMENT[-1]})")
    cp.save_fig(OUT / "rank_error_per_season.png")
    print("--> The league changed a lot between eras, so only the development seasons choose the model; the older eras show whether the ranking of the algorithms holds.")
    nl()

    section("8. Random forest: share of the features drawn at random at each split")
    ATTRIBUTES = ["sqrt", 0.33, 0.5, 1.0]
    att = pd.DataFrame([{"max_features": str(a), "min_samples_leaf": v, **summarize(evaluate("Random forest", v, attributes = a))} for a in ATTRIBUTES for v in ALGORITHMS["Random forest"][2][1]])
    att.round(4).to_csv(OUT / "attributes_study.csv", index = False)
    best_att = att.loc[att.groupby("max_features", sort = False)["mae"].idxmin()].set_index("max_features")
    print(best_att[["min_samples_leaf", "mae", "mae_std", "rank_error", "spearman", "seasons_better_than_baseline"]].round(3).to_string())
    print(f"--> Lowest MAE with max_features {best_att['mae'].idxmin()} ({best_att['mae'].min():.2f}), which {'is' if best_att['mae'].idxmin() == str(FOREST_ATTRIBUTES) else 'is not'} the value the forest uses in sections 1-6 ({FOREST_ATTRIBUTES}).")
    print(f"Saved in {cd.rel(OUT)}/")
    nl()
