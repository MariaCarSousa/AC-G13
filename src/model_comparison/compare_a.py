import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from utils import common_data_funcs as cd
from utils import common_metric_funcs as cmet
from utils import common_model_funcs as cm
from utils import common_plot_funcs as cp
from utils.separators import section

OUT = cd.out_dir("model_evaluation", "compare_a")
WINDOW = 9
DEVELOPMENT = cm.DEVELOPMENT_YEARS  # 1995-2003
TARGET = "points_%"

FEATURES = [
    "last_season_points_%", "last_3_seasons_points_%", "last_season_points_%_change", "last_season_rank_0_to_1", "last_season_goals_for_per_game", "last_season_goals_against_per_game", "last_season_power_play_%", "last_season_penalty_kill_%", "last_season_penalty_minutes_per_game", "last_season_made_playoffs", "last_season_playoff_wins",
    "players_avg_age", "players_last_season_points", "top3_players_points_per_game", "players_with_20_goals", "players_awards", "goalies_last_season_save_%", "goalies_last_season_goals_against_per_60",
    "coach_new_this_season", "last_season_coach_changed", "coach_seasons_with_team", "coach_seasons_total", "coach_win_%", "coach_playoff_wins", "coach_awards",
]

MODEL_NAMES = {"baseline": "Baseline (last season)", "ridge": "Ridge", "knn": "kNN", "tree": "Decision tree", "forest": "Random forest", "boosting": "Gradient boosting"}

df = cd.load_team_seasons()
known = cd.valid_target_seasons(df, TARGET)
YEARS = [y for y in known[WINDOW:] if y <= DEVELOPMENT[-1]]

# Imputation and scaling are within the pipeline, so they are fitted on the training seasons only
# Some columns are empty in the old seasons (no power play or shots stats), so the imputer fills them with a constant and the models just ignore them.
def imputer():
    return SimpleImputer(strategy = "median", keep_empty_features = True)

ALGORITHMS = {
    "ridge": (1.0, True, ("alpha", [1, 10, 100, 1000]), lambda v: Ridge(alpha = v)),
    "knn": (15, True, ("k", [5, 15, 30, 60]), lambda v: KNeighborsRegressor(n_neighbors = v)),
    "tree": (4, False, ("max_depth", [2, 4, 6, 10]), lambda v: DecisionTreeRegressor(max_depth = v, random_state = 0)),
    "forest": (5, False, ("min_samples_leaf", [1, 5, 20, 50]), lambda v: RandomForestRegressor(n_estimators = 300, min_samples_leaf = v, random_state = 0, n_jobs = -1)),
    "boosting": (200, False, ("n_estimators", [50, 100, 200, 400]), lambda v: GradientBoostingRegressor(n_estimators = v, max_depth = 2, learning_rate = 0.05, random_state = 0)),
}

def make(name, value):
    _, scale, _, factory = ALGORITHMS[name]
    return make_pipeline(*([imputer()] + ([StandardScaler()] if scale else []) + [factory(value)]))

def make_models():
    return {name: make(name, git) for name, (git, _, _, _) in ALGORITHMS.items()}

def predict_season(year):
    train = cm.training_seasons(df, known, year, WINDOW)
    test = df[df["year"] == year]
    preds = {"baseline": test["last_season_points_%"].fillna(train[TARGET].mean())}
    for name, model in make_models().items():
        model.fit(train[FEATURES], train[TARGET])
        preds[name] = pd.Series(model.predict(test[FEATURES]), index = test.index)
    return test, preds

def scores(test, pred):
    return {"rank_error": cmet.rank_error(test, pred), "mae": cmet.standings_mae(test, pred), "spearman": cmet.spearman_by_group(test, pred)}

if __name__ == "__main__":
    rows = []
    for year in YEARS:
        test, preds = predict_season(year)
        for name, pred in preds.items():
            rows.append({"year": year, "model": name, **scores(test, pred)})
    results = pd.DataFrame(rows)
    by_year = results.pivot(index = "year", columns = "model", values = "rank_error")

    # csv files with names that are easier to read
    readable = results.rename(columns = {"year": "test_season", "rank_error": "rank_error_0_to_1", "mae": "mae_standings_points"})
    readable["model"] = readable["model"].map(MODEL_NAMES)
    readable.round(3).to_csv(OUT / "results.csv", index = False)
    by_year.rename(columns = MODEL_NAMES).round(3).to_csv(OUT / "rank_error_per_season.csv", index_label = "test_season")

    def summary_of(years):
        part = results[results["year"].isin(years)]
        part_by_year = by_year.loc[by_year.index.isin(years)]
        summary = part.groupby("model")[["rank_error", "mae", "spearman"]].mean()
        summary["seasons_better_than_baseline"] = part_by_year.lt(part_by_year["baseline"], axis = 0).sum()
        return summary.sort_values("rank_error")

    # the league changed a lot, so we also look at each era on its own
    eras = {f"all seasons ({YEARS[0]}-{YEARS[-1]})": YEARS, f"{YEARS[0]}-1966 (before the 1967 expansion)": range(YEARS[0], 1967), "1967-1994": range(1967, 1995), f"{DEVELOPMENT[0]}-{DEVELOPMENT[-1]} (development seasons)": DEVELOPMENT}
    print("Mean rank error (0 to 1 scale, lower is better); MAE in standings points per team")
    for era, years in eras.items():
        n = sum(y in years for y in YEARS)
        print(f"\n{era}, {n} seasons:")
        print(summary_of(years).round(3))

    by_year.rename(columns = MODEL_NAMES).plot(figsize = (10, 5))
    plt.ylabel("mean rank error (0 to 1)")
    plt.title("Task (a): rank error per season (up to 2003)")
    plt.tight_layout()
    plt.savefig(OUT / "rank_error_per_season.png")
    plt.close()

    # the best algorithm on the development seasons (the one predict_a.py should use)
    best = [m for m in summary_of(DEVELOPMENT).index if m != "baseline"][0]
    print(f"\nBest model on {DEVELOPMENT[0]}-{DEVELOPMENT[-1]} with the git settings (rank error): {MODEL_NAMES[best]}")

    section("Hyper-parameters: each algorithm with 4 values of its main hyper-parameter (one of them the git setting), with fit and predict times, development seasons")
    # chosen by the MAE in standings points: with 5 teams per division the rank error moves in steps of 0.008, too coarse to choose with (as in predict_a.py); rank error and Spearman also reported
    rows = []
    for year in DEVELOPMENT:
        train, test = cm.training_seasons(df, known, year, WINDOW), df[df["year"] == year]
        for name, (git, _, (param, values), _) in ALGORITHMS.items():
            for v in values:
                m = make(name, v)
                with cm.Timer() as t_fit:
                    m.fit(train[FEATURES], train[TARGET])
                with cm.Timer() as t_pred:
                    pred = pd.Series(m.predict(test[FEATURES]), index = test.index)
                fitted = pd.Series(m.predict(train[FEATURES]), index = train.index)
                base = test["last_season_points_%"].fillna(train[TARGET].mean())
                rows.append({"algorithm": MODEL_NAMES[name], "parameter": param, "value": v, "git_setting": v == git, **scores(test, pred), "training_mae": cmet.standings_mae(train, fitted), "better_than_baseline": cmet.standings_mae(test, pred) < cmet.standings_mae(test, base), "fit_seconds": t_fit.seconds, "predict_seconds": t_pred.seconds})
    per_value = pd.DataFrame(rows)
    by_value = per_value.groupby(["algorithm", "parameter", "value"], sort = False).agg(mae = ("mae", "mean"), mae_std = ("mae", "std"), training_mae = ("training_mae", "mean"), rank_error = ("rank_error", "mean"), spearman = ("spearman", "mean"), seasons_better_than_baseline = ("better_than_baseline", "sum"), git_setting = ("git_setting", "first"), fit_ms = ("fit_seconds", lambda x: 1000 * x.mean()), predict_ms = ("predict_seconds", lambda x: 1000 * x.mean())).reset_index()
    by_value.round(4).to_csv(OUT / "algorithms_by_parameter.csv", index = False)
    tuned = by_value.loc[by_value.groupby("algorithm")["mae"].idxmin()].set_index("algorithm")
    tuned["mae_with_git_setting"] = by_value[by_value["git_setting"]].set_index("algorithm")["mae"]
    tuned = tuned[["parameter", "value", "mae", "mae_std", "mae_with_git_setting", "rank_error", "spearman", "seasons_better_than_baseline", "fit_ms", "predict_ms"]].sort_values("mae")
    tuned.round(4).to_csv(OUT / "algorithms_summary.csv")
    print(tuned.round(3).to_string())

    chosen = tuned.index[0]
    chosen_key = next(k for k, n in MODEL_NAMES.items() if n == chosen)
    chosen_value = next(v for v in ALGORITHMS[chosen_key][2][1] if v == tuned.loc[chosen, "value"])  # the original value (an int stays an int)
    print(f"-> Lowest MAE: {chosen} ({tuned.loc[chosen, 'parameter']} {chosen_value}, {tuned.loc[chosen, 'mae']:.2f} points per team); the differences between the best algorithms are smaller than their variation between seasons (mae_std).")
    
    fig, axes = plt.subplots(1, 2, figsize = (16, 5.5))
    axes[0].barh(tuned.index, tuned["mae"], xerr = tuned["mae_std"], color = ["#C44E52" if a == chosen else "#4C72B0" for a in tuned.index])
    axes[0].invert_yaxis()
    axes[0].set(xlabel = "MAE (standings points per team; bar = std over the seasons)", title = "algorithms on 1995-2003, best value of each (lower is better)")
    axes[0].set_xlim(left = tuned["mae"].min() * 0.7)
    axes[1].scatter(tuned["fit_ms"], tuned["mae"])
    for a, r in tuned.iterrows():
        axes[1].annotate(a, (r["fit_ms"], r["mae"]), fontsize = 8, xytext = (4, 2), textcoords = "offset points")
    axes[1].set(xscale = "symlog", xlabel = "fit time per season (ms, log scale)", ylabel = "MAE", title = "error vs training time")
    cp.save_fig(OUT / "algorithms.png")

    section("Algorithm behavior: training vs validation MAE for each value of the hyper-parameter")
    print(by_value[["algorithm", "parameter", "value", "training_mae", "mae"]].rename(columns = {"mae": "validation_mae"}).round(3).to_string(index = False))
    fig, axes = plt.subplots(1, 5, figsize = (22, 4.5))
    for ax, name in zip(axes, by_value["algorithm"].unique()):
        c = by_value[by_value["algorithm"] == name]
        x = range(len(c))
        ax.plot(x, c["training_mae"], marker = "o", label = "training seasons")
        ax.plot(x, c["mae"], marker = "o", label = "predicted season")
        ax.set_xticks(list(x), [f"{v:g}" for v in c["value"]])
        ax.set(title = name, xlabel = c["parameter"].iloc[0], ylabel = "MAE")
    axes[0].legend()
    plt.suptitle("effect of the main hyper-parameter: a big gap between the two lines = over-fitting [slides 06, bias-variance trade-off]")
    cp.save_fig(OUT / "validation_curves.png", tight = True)
    print("-> Where the training error is much lower than the validation error the model over-fits (deep trees, small leaves, small k, many iterations, small alpha); where both are high it under-fits.")

    # Missing values: which imputer should the final model use?
    # 1) hide 10% of the KNOWN values of each training window, fill them with each imputer and measure the error (in standard deviations of the feature, so all features count the same)
    # 2) the effect of each imputer on the chosen algorithm, on the development seasons
    IMPUTERS = ["median", "knn", "iterative"]
    rng = np.random.default_rng(0)
    hidden = []
    for year in DEVELOPMENT:
        X = cm.training_seasons(df, known, year, WINDOW)[FEATURES].astype(float).to_numpy()
        X = X[:, ~np.all(np.isnan(X), axis = 0)]  # columns empty in the whole window have nothing to recover
        std = np.nanstd(X, axis = 0)
        hide = (rng.random(X.shape) < 0.10) & ~np.isnan(X)
        X_hidden = X.copy()
        X_hidden[hide] = np.nan
        for kind in IMPUTERS:
            filled = cm.make_miss_vals_filler(kind).fit_transform(X_hidden)
            hidden.append({"imputer": kind, "error_in_std": (np.abs(filled - X)[hide] / np.broadcast_to(std, X.shape)[hide]).mean()})
    effect = []
    for kind in IMPUTERS:
        per = []
        for year in DEVELOPMENT:
            train, test = cm.training_seasons(df, known, year, WINDOW), df[df["year"] == year]
            pred = pd.Series(cm.pipeline(ALGORITHMS[chosen_key][3](chosen_value), scale = ALGORITHMS[chosen_key][1], impute = kind).fit(train[FEATURES], train[TARGET]).predict(test[FEATURES]), index = test.index)
            per.append(scores(test, pred))
        per = pd.DataFrame(per)
        effect.append({"imputer": kind, "rank_error": per["rank_error"].mean(), "mae": per["mae"].mean(), "spearman": per["spearman"].mean()})
    imputation = pd.DataFrame(hidden).groupby("imputer")["error_in_std"].agg(["mean", "std"]).add_prefix("hidden_values_error_").join(pd.DataFrame(effect).set_index("imputer")).loc[IMPUTERS]
    imputation.round(4).to_csv(OUT / "imputation_study.csv")
    section(f"Missing values: error filling hidden values (in std of the feature) and effect on {chosen} ({tuned.loc[chosen, 'parameter']} {chosen_value}), development seasons")
    print(imputation.round(4).to_string())
    print(f"-> Lowest error on the hidden values: {imputation['hidden_values_error_mean'].idxmin()}; lowest MAE: {imputation['mae'].idxmin()}. predict_a.IMPUTER should be the first, unless it makes the predictions worse.")

    section(f"Combining {chosen} with the baseline: prediction = w x model + (1 - w) x last season's points %, development seasons")
    WEIGHTS = [0, 0.25, 0.5, 0.75, 1]
    blend_rows = []
    for year in DEVELOPMENT:
        train, test = cm.training_seasons(df, known, year, WINDOW), df[df["year"] == year]
        model_pred = pd.Series(make(chosen_key, chosen_value).fit(train[FEATURES], train[TARGET]).predict(test[FEATURES]), index = test.index)
        base = test["last_season_points_%"].fillna(train[TARGET].mean())
        for w in WEIGHTS:
            blend_rows.append({"weight_of_model": w, **scores(test, w * model_pred + (1 - w) * base)})
    blend = pd.DataFrame(blend_rows).groupby("weight_of_model").agg(mae = ("mae", "mean"), mae_std = ("mae", "std"), rank_error = ("rank_error", "mean"), spearman = ("spearman", "mean"))
    blend.round(4).to_csv(OUT / "blend_study.csv")
    print(blend.round(3).to_string())
    best_w = blend["mae"].idxmin()
    print(f"-> Lowest MAE with weight {best_w:g} on the model ({blend.loc[best_w, 'mae']:.2f} vs {blend.loc[1, 'mae']:.2f} for the model alone). predict_a.py combines them only if a weight between 0 and 1 is clearly better than the model alone.")
    print(f"Saved in {cd.rel(OUT)}/")
