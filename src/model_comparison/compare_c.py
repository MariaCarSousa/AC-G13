import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

from utils import common_data_funcs as cd
from utils import common_metric_funcs as cmet
from utils import common_model_funcs as cm
from utils import common_plot_funcs as cp
from utils.separators import section, title

warnings.filterwarnings("ignore")
OUT = cd.out_dir("model_evaluation", "compare_c")
cp.set_theme()
pd.set_option("display.width", 220)
WINDOW = 9
DEVELOPMENT = cm.DEVELOPMENT_YEARS
TARGET = "pim"
TEAM = "PHI"

FEATURES = [
    "last_season_pim", "last_season_gp", "last_3_seasons_pim", "last_3_seasons_pim_per_game", "last_3_seasons_gp", "career_pim", "career_gp", "career_seasons", "seasons_since_last_played", "career_pim_per_point", "career_100_pim_seasons",
    "last_season_points_per_game", "last_season_plus_minus_per_game", "last_season_pp_points_per_game", "last_season_sh_points_per_game", "last_season_shots_per_game", "career_points_per_game",
    "changed_team", "team_last_season_pim_vs_league", "league_last_season_pim_per_game", "age", "height", "weight", "is_goalie", "is_defenceman", "is_winger", "no_nhl_history",
]

df = cd.load_player_seasons()
known = cd.valid_target_seasons(df, TARGET)
YEARS = [y for y in DEVELOPMENT if y in known]

ALGORITHMS = {
    "Ridge": (True, ("alpha", [1, 10, 100, 1000]), lambda v: Ridge(alpha = v)),
    "kNN": (True, ("k", [5, 15, 50, 150]), lambda v: KNeighborsRegressor(n_neighbors = v)),
    "Decision tree": (False, ("max_depth", [3, 6, 10, 15]), lambda v: DecisionTreeRegressor(max_depth = v, random_state = 0)),
    "Random forest": (False, ("min_samples_leaf", [5, 20, 50, 100]), lambda v: RandomForestRegressor(n_estimators = 200, min_samples_leaf = v, max_features = 0.33, random_state = 0, n_jobs = -1)),
    "AdaBoost": (False, ("n_estimators", [25, 50, 100, 200]), lambda v: AdaBoostRegressor(estimator = DecisionTreeRegressor(max_depth = 3), n_estimators = v, random_state = 0)),
}


def make(name, value, impute = "median", log_target = False):
    scale, _, factory = ALGORITHMS[name]
    model = cm.pipeline(factory(value), scale = scale, impute = impute)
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


def evaluate(name, value, impute = "median", log_target = False, drop_enforcers = False):
    rows = []
    for year in YEARS:
        train, test = cm.training_seasons(df, known, year, WINDOW, target = TARGET), season(year)
        if drop_enforcers:
            train = train[train[TARGET] <= train[TARGET].quantile(0.99)]
        m = make(name, value, impute, log_target)
        with cm.Timer() as t_fit:
            m.fit(train[FEATURES], train[TARGET])
        with cm.Timer() as t_pred:
            pred = np.clip(m.predict(test[FEATURES]), 0, None)
        s = scores(test, pred)
        rows.append({"test_season": year, **s, "training_mae": cmet.mae(train[TARGET], np.clip(m.predict(train[FEATURES]), 0, None)), "better_than_baseline": s["mae"] < cmet.mae(test[TARGET], baseline(test, train)), "fit_seconds": t_fit.seconds, "predict_seconds": t_pred.seconds})
    return pd.DataFrame(rows)


def summarize(per):
    return {"mae": per["mae"].mean(), "mae_std": per["mae"].std(), "training_mae": per["training_mae"].mean(), "rmse": per["rmse"].mean(), "spearman": per["spearman"].mean(), "mae_flyers": per["mae_flyers"].mean(), "seasons_better_than_baseline": int(per["better_than_baseline"].sum()), "fit_ms": 1000 * per["fit_seconds"].mean(), "predict_ms": 1000 * per["predict_seconds"].mean()}


if __name__ == "__main__":
    title("Task (c): comparisons on the development seasons 1995-2003")

    section("1. Algorithms (9 training seasons, median imputer, each algorithm at the best value of its hyper-parameter)")
    by_value = []
    for name, (_, (param, values), _) in ALGORITHMS.items():
        for v in values:
            by_value.append({"algorithm": name, "parameter": param, "value": v, **summarize(evaluate(name, v))})
            print(f"  {name} {param} {v}: MAE {by_value[-1]['mae']:.2f}")
    by_value = pd.DataFrame(by_value)
    by_value.round(4).to_csv(OUT / "algorithms_by_parameter.csv", index = False)
    base = pd.DataFrame([scores(season(y), baseline(season(y), cm.training_seasons(df, known, y, WINDOW, target = TARGET))) for y in YEARS])
    best = by_value.loc[by_value.groupby("algorithm")["mae"].idxmin()].set_index("algorithm")
    summary = best[["parameter", "value", "mae", "mae_std", "rmse", "spearman", "mae_flyers", "seasons_better_than_baseline", "fit_ms", "predict_ms"]].sort_values("mae")
    summary.loc["Baseline (last season's PIM)", ["mae", "mae_std", "rmse", "spearman", "mae_flyers"]] = [base["mae"].mean(), base["mae"].std(), base["rmse"].mean(), base["spearman"].mean(), base["mae_flyers"].mean()]
    summary.round(4).to_csv(OUT / "algorithms_summary.csv")
    print(f"\n{len(YEARS)} seasons, ~{len(season(YEARS[-1]))} players each; MAE and RMSE in penalty minutes per player (lower is better), Spearman (higher is better)")
    print(summary.round(3).to_string())
    
    chosen = summary.drop(index = "Baseline (last season's PIM)")["mae"].idxmin()
    value = next(v for v in ALGORITHMS[chosen][1][1] if v == summary.loc[chosen, "value"])
    print(f"-> Best MAE: {chosen} ({ALGORITHMS[chosen][1][0]} {value}, MAE {summary.loc[chosen, 'mae']:.2f}).")
    
    fig, axes = plt.subplots(1, 2, figsize = (16, 5.5))
    axes[0].barh(summary.index, summary["mae"], xerr = summary["mae_std"], color = ["#8C8C8C" if a.startswith("Baseline") else "#C44E52" if a == chosen else "#4C72B0" for a in summary.index])
    axes[0].invert_yaxis()
    axes[0].set(xlabel = "MAE (penalty minutes per player; bar = std over the seasons)", title = "regressors on 1995-2003, best value of each (lower is better)")
    s1 = summary.drop(index = "Baseline (last season's PIM)")
    axes[1].scatter(s1["fit_ms"], s1["mae"])
    for a, r in s1.iterrows():
        axes[1].annotate(a, (r["fit_ms"], r["mae"]), fontsize = 8, xytext = (4, 2), textcoords = "offset points")
    axes[1].set(xscale = "symlog", xlabel = "fit time per season (ms, log scale)", ylabel = "MAE", title = "error vs training time")
    cp.save_fig(OUT / "algorithms.png")

    section("2. Algorithm behaviour: training vs validation MAE for each value of the hyper-parameter")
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
    plt.suptitle("effect of the main hyper-parameter: a big gap between the two lines = over-fitting [slides 06, bias-variance trade-off]")
    cp.save_fig(OUT / "validation_curves.png", tight = True)
    print("-> Where the training error is much lower than the validation error the model over-fits (deep trees, small leaves, small k); where both are high it under-fits.")

    section("3. Missing values (players without NHL history: rookies, players back from Europe or the minors)")
    print(f"Share of player-seasons 1995-2003 without last season's PIM: {df[df['year'].isin(YEARS)]['last_season_pim'].isna().mean():.1%}")
    imp = pd.DataFrame({i: summarize(evaluate(chosen, value, impute = i)) for i in ["median", "knn", "iterative"]}).T
    imp.round(4).to_csv(OUT / "imputation_study.csv")
    print(imp[["mae", "mae_std", "rmse", "spearman", "seasons_better_than_baseline"]].round(3).to_string())

    section("4. Transforming the target: PIM as it is vs log(1 + PIM)")
    tl = pd.DataFrame({"PIM as it is": summarize(evaluate(chosen, value)), "log(1 + PIM), transformed back": summarize(evaluate(chosen, value, log_target = True))}).T
    tl.round(4).to_csv(OUT / "target_study.csv")
    print(tl[["mae", "mae_std", "rmse", "spearman", "mae_flyers", "seasons_better_than_baseline"]].round(3).to_string())

    section("5. Outliers: training without the enforcers (the 1% of player-seasons with the most PIM)")
    out = pd.DataFrame({"all training rows": summarize(evaluate(chosen, value)), "enforcers removed": summarize(evaluate(chosen, value, drop_enforcers = True))}).T
    out.round(4).to_csv(OUT / "outlier_study.csv")
    print(out[["mae", "mae_std", "rmse", "spearman", "mae_flyers"]].round(3).to_string())

    section("6. The treatments that lowered the MAE, together")
    pick_impute, pick_log, pick_drop = imp["mae"].idxmin(), tl["mae"].idxmin().startswith("log"), out["mae"].idxmin() == "enforcers removed"
    together = pd.DataFrame({"chosen algorithm, median, PIM as it is, all rows": summarize(evaluate(chosen, value)), f"{pick_impute}, {'log target' if pick_log else 'PIM as it is'}, enforcers {'removed' if pick_drop else 'kept'}": summarize(evaluate(chosen, value, impute = pick_impute, log_target = pick_log, drop_enforcers = pick_drop))}).T
    together.round(4).to_csv(OUT / "treatments_together.csv")
    print(together[["mae", "mae_std", "rmse", "spearman", "mae_flyers", "seasons_better_than_baseline"]].round(3).to_string())
    print("-> predict_c.py uses the algorithm of section 1 and these treatments if together they lower the MAE; otherwise the simple version.")
    print(f"Saved in {cd.rel(OUT)}/")
