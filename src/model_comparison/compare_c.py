import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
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

title("Task C model comparison")

OUT = cd.out_dir("model_evaluation", "compare_c")
WINDOW = 9
DEVELOPMENT = cm.DEVELOPMENT_YEARS
TARGET = "pim"
TEAM = "PHI"
BASELINE = "Baseline (last season's PIM)"

FEATURES = cd.PLAYER_CANDIDATES

df = cd.load_player_seasons()
known = cd.valid_target_seasons(df, TARGET)
YEARS = [y for y in DEVELOPMENT if y in known]

FOREST_ATTRIBUTES = "sqrt"
ALGORITHMS = {
    "Ridge": (True, ("alpha", [1, 10, 100, 1000]), lambda v: Ridge(alpha = v)),
    "kNN": (True, ("k", [5, 15, 50, 150]), lambda v: KNeighborsRegressor(n_neighbors = v)),
    "Decision tree": (False, ("max_depth", [3, 6, 10, 15]), lambda v: DecisionTreeRegressor(max_depth = v, random_state = 0)),
    "Random forest": (False, ("min_samples_leaf", [5, 20, 50, 100]), lambda v, a = FOREST_ATTRIBUTES: RandomForestRegressor(n_estimators = 200, min_samples_leaf = v, max_features = a, random_state = 0, n_jobs = -1)),
    "Gradient boosting": (False, ("n_estimators", [50, 100, 200, 400]), lambda v: GradientBoostingRegressor(n_estimators = v, max_depth = 2, learning_rate = 0.05, random_state = 0)),
}
IMPUTERS = ["median", "knn", "iterative"]


def make(name, value, impute = "median", log_target = False, attributes = None):
    scale, _, factory = ALGORITHMS[name]
    model = cm.pipeline(factory(value) if attributes is None else factory(value, attributes), scale = scale, impute = impute)
    return TransformedTargetRegressor(regressor = model, func = np.log1p, inverse_func = np.expm1) if log_target else model

def season(year):
    rows = df[df["year"] == year]
    return rows[rows[TARGET].notna()]

def baseline(test, train):
    position_median = test["position"].map(train.groupby("position")[TARGET].median()).fillna(train[TARGET].median())
    return test["last_season_pim"].fillna(position_median)

def scores(test, pred):
    y, pred = test[TARGET].to_numpy(float), np.asarray(pred, dtype = float)
    team = ((test["franchID"] == TEAM) & (test["team_id"] == TEAM)).to_numpy()
    return {"mae": cmet.mae(y, pred), "rmse": cmet.rmse(y, pred), "spearman": cmet.spearman(y, pred) if np.std(pred) > 0 else np.nan, "mae_flyers": cmet.mae(y[team], pred[team])}

def evaluate(name, value, impute = "median", log_target = False, drop_enforcers = False, attributes = None):
    rows = []
    for year in YEARS:
        train, test = cm.training_seasons(df, known, year, WINDOW, target = TARGET), season(year)
        base = baseline(test, train)
        if drop_enforcers:
            train = train[train[TARGET] <= train[TARGET].quantile(0.99)]
        m = make(name, value, impute, log_target, attributes)
        with cm.Timer() as t_fit:
            m.fit(train[FEATURES], train[TARGET])
        with cm.Timer() as t_pred:
            pred = np.clip(m.predict(test[FEATURES]), 0, None)
        s = scores(test, pred)
        rows.append({"test_season": year, **s, "training_mae": cmet.mae(train[TARGET], np.clip(m.predict(train[FEATURES]), 0, None)), "better_than_baseline": s["mae"] < cmet.mae(test[TARGET], base), "fit_seconds": t_fit.seconds, "predict_seconds": t_pred.seconds})
    return pd.DataFrame(rows)

def baseline_seasons():
    return pd.DataFrame([{"test_season": y, **scores(season(y), baseline(season(y), cm.training_seasons(df, known, y, WINDOW, target = TARGET)))} for y in YEARS])

def summarize(per):
    return {"mae": per["mae"].mean(), "mae_std": per["mae"].std(), "training_mae": per["training_mae"].mean(), "rmse": per["rmse"].mean(), "spearman": per["spearman"].mean(), "mae_flyers": per["mae_flyers"].mean(), "seasons_better_than_baseline": int(per["better_than_baseline"].sum()), "fit_ms": 1000 * per["fit_seconds"].mean(), "predict_ms": 1000 * per["predict_seconds"].mean()}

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
    runs = {(name, v): evaluate(name, v) for name, (_, (_, values), _) in ALGORITHMS.items() for v in values}
    by_value = pd.DataFrame([{"algorithm": name, "parameter": ALGORITHMS[name][1][0], "value": v, **summarize(per)} for (name, v), per in runs.items()])
    by_value.round(4).to_csv(OUT / "algorithms_by_parameter.csv", index = False)
    base = baseline_seasons()
    best = by_value.loc[by_value.groupby("algorithm", sort = False)["mae"].idxmin()].set_index("algorithm")
    best_value = {name: next(v for v in ALGORITHMS[name][1][1] if v == best.loc[name, "value"]) for name in ALGORITHMS}
    summary = best[["parameter", "value", "mae", "mae_std", "training_mae", "rmse", "spearman", "mae_flyers", "seasons_better_than_baseline", "fit_ms", "predict_ms"]].sort_values("mae")
    summary.loc[BASELINE, ["mae", "mae_std", "rmse", "spearman", "mae_flyers"]] = [base["mae"].mean(), base["mae"].std(), base["rmse"].mean(), base["spearman"].mean(), base["mae_flyers"].mean()]
    summary.round(4).to_csv(OUT / "algorithms_summary.csv")
    per_season = pd.concat([runs[(name, best_value[name])][["test_season", "mae", "rmse", "spearman", "mae_flyers"]].assign(algorithm = name) for name in ALGORITHMS] + [base.assign(algorithm = BASELINE)])
    per_season[["algorithm", "test_season", "mae", "rmse", "spearman", "mae_flyers"]].round(4).to_csv(OUT / "algorithms_per_season.csv", index = False)
    print(f"{len(YEARS)} seasons, ~{len(season(YEARS[-1]))} players each; MAE and RMSE in penalty minutes per player, lower is better; Spearman, higher is better")
    print(summary.round(3).to_string())
    models = summary.drop(index = BASELINE)
    chosen, second = models.index[0], models.index[1]
    value = best_value[chosen]
    gap = models.loc[second, "mae"] - models.loc[chosen, "mae"]
    print(f"--> Lowest MAE: {chosen} ({ALGORITHMS[chosen][1][0]} {value}, {summary.loc[chosen, 'mae']:.2f} penalty minutes per player); the gap to {second} ({gap:.2f}) is {'smaller' if gap < models.loc[chosen, 'mae_std'] else 'larger'} than the variation between seasons (mae_std {models.loc[chosen, 'mae_std']:.2f}).")

    fig, axes = plt.subplots(1, 2, figsize = (16, 5.5))
    axes[0].barh(summary.index, summary["mae"], xerr = summary["mae_std"], color = ["#8C8C8C" if a == BASELINE else "#C44E52" if a == chosen else "#4C72B0" for a in summary.index])
    axes[0].invert_yaxis()
    axes[0].set(xlabel = "MAE (penalty minutes per player; bar = std over the seasons)", title = f"regressors on {DEVELOPMENT[0]}-{DEVELOPMENT[-1]}, best value of each (lower is better)")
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
        ax.plot(x, c["training_mae"], marker = "o", label = "training seasons")
        ax.plot(x, c["mae"], marker = "o", label = "predicted season")
        ax.set_xticks(list(x), [f"{v:g}" for v in c["value"]])
        ax.set(title = name, xlabel = c["parameter"].iloc[0], ylabel = "MAE")
    axes[0].legend()
    plt.suptitle("effect of the main hyper-parameter: a big gap between the two lines = over-fitting")
    cp.save_fig(OUT / "validation_curves.png", tight = True)
    print("--> Where the training error is much lower than the validation error, the model over-fits (deep trees, small leaves, small k, many iterations, small alpha); where both are high, it under-fits.")
    nl()

    section(f"3. Missing values: error filling hidden values (in std of the feature) and effect on {chosen} ({ALGORITHMS[chosen][1][0]} {value})")
    print(f"Share of player-seasons {YEARS[0]}-{YEARS[-1]} without last season's PIM (rookies, players back from Europe or the minors): {df[df['year'].isin(YEARS)]['last_season_pim'].isna().mean():.1%}")
    imp = pd.DataFrame({kind: {**hidden_values_error(kind), **summarize(evaluate(chosen, value, impute = kind))} for kind in IMPUTERS}).T
    imp.round(4).to_csv(OUT / "imputation_study.csv")
    print(imp[["hidden_values_error_mean", "hidden_values_error_std", "mae", "mae_std", "rmse", "spearman", "mae_flyers", "seasons_better_than_baseline"]].round(3).to_string())
    print(f"--> Lowest error on the hidden values: {imp['hidden_values_error_mean'].astype(float).idxmin()}; lowest MAE: {imp['mae'].astype(float).idxmin()}.")
    nl()

    section("4. Outliers: training without the enforcers (the 1% of player-seasons with the most PIM)")
    out = pd.DataFrame({"all training rows": summarize(evaluate(chosen, value)), "enforcers removed": summarize(evaluate(chosen, value, drop_enforcers = True))}).T
    out.round(4).to_csv(OUT / "outlier_study.csv")
    print(out[["mae", "mae_std", "rmse", "spearman", "mae_flyers", "seasons_better_than_baseline"]].round(3).to_string())
    print(f"--> Removing the enforcers {'lowers' if out.loc['enforcers removed', 'mae'] < out.loc['all training rows', 'mae'] else 'does not lower'} the MAE ({out.loc['enforcers removed', 'mae']:.2f} vs {out.loc['all training rows', 'mae']:.2f}).")
    nl()

    section("5. Transforming the target: PIM as it is vs log(1 + PIM)")
    tl = pd.DataFrame({"PIM as it is": summarize(evaluate(chosen, value)), "log(1 + PIM), transformed back": summarize(evaluate(chosen, value, log_target = True))}).T
    tl.round(4).to_csv(OUT / "target_study.csv")
    print(tl[["mae", "mae_std", "rmse", "spearman", "mae_flyers", "seasons_better_than_baseline"]].round(3).to_string())
    print(f"--> The log target {'lowers' if tl.loc['log(1 + PIM), transformed back', 'mae'] < tl.loc['PIM as it is', 'mae'] else 'does not lower'} the MAE ({tl.loc['log(1 + PIM), transformed back', 'mae']:.2f} vs {tl.loc['PIM as it is', 'mae']:.2f}).")
    nl()

    section("6. The treatments that lowered the MAE, together")
    pick_impute, pick_log, pick_drop = imp["mae"].astype(float).idxmin(), tl["mae"].astype(float).idxmin().startswith("log"), out["mae"].astype(float).idxmin() == "enforcers removed"
    simple, combined = f"{chosen}, median, PIM as it is, all rows", f"{chosen}, {pick_impute}, {'log target' if pick_log else 'PIM as it is'}, enforcers {'removed' if pick_drop else 'kept'}"
    together = pd.DataFrame({simple: summarize(evaluate(chosen, value)), combined: summarize(evaluate(chosen, value, impute = pick_impute, log_target = pick_log, drop_enforcers = pick_drop))}).T
    together.round(4).to_csv(OUT / "treatments_together.csv")
    print(together[["mae", "mae_std", "rmse", "spearman", "mae_flyers", "seasons_better_than_baseline"]].round(3).to_string())
    print(f"--> Together the treatments {'lower' if together.loc[combined, 'mae'] < together.loc[simple, 'mae'] else 'do not lower'} the MAE ({together.loc[combined, 'mae']:.2f} vs {together.loc[simple, 'mae']:.2f}); predict_c.py should use them only if they do.")
    nl()

    section("7. Random forest: share of the features drawn at random at each split")
    ATTRIBUTES = ["sqrt", 0.33, 0.5, 1.0]
    att = pd.DataFrame([{"max_features": str(a), "min_samples_leaf": v, **summarize(evaluate("Random forest", v, attributes = a))} for a in ATTRIBUTES for v in ALGORITHMS["Random forest"][1][1]])
    att.round(4).to_csv(OUT / "attributes_study.csv", index = False)
    best_att = att.loc[att.groupby("max_features", sort = False)["mae"].idxmin()].set_index("max_features")
    print(best_att[["min_samples_leaf", "mae", "mae_std", "rmse", "spearman", "mae_flyers", "seasons_better_than_baseline"]].round(3).to_string())
    print(f"--> Lowest MAE with max_features {best_att['mae'].idxmin()} ({best_att['mae'].min():.2f}), which {'is' if best_att['mae'].idxmin() == str(FOREST_ATTRIBUTES) else 'is not'} the value the forest uses in sections 1-6 ({FOREST_ATTRIBUTES}).")
    print(f"Saved in {cd.rel(OUT)}/")
    nl()
