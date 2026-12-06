import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree, export_text

from src.predictions import predict_a as pa
from src.predictions import predict_b as pb
from src.predictions import predict_c as pc
from utils import common_data_funcs as cd
from utils import common_model_funcs as cm
from utils import common_plot_funcs as cp
from utils.separators import section, title

OUT = cd.out_dir("model_evaluation", "explain")
cp.set_theme()


def final_setting(task, module, year):
    path = cd.OUTPUT / f"prediction_{task}" / f"final_setting_{year}.csv"
    if path.exists():
        row = pd.read_csv(path).iloc[0]
        return (int(row["value"]) if task in ("a", "c") else float(row["value"])), int(row["window"])
    return module.choose(year)[0]

def barh(series, xlabel, name, tname):
    plt.figure(figsize = (9, 0.3 * len(series) + 1.5))
    series.plot.barh(color = ["#C44E52" if v < 0 else "#4C72B0" for v in series])
    plt.axvline(0, color = "k", lw = 1)
    plt.xlabel(xlabel)
    plt.title(tname)
    cp.save_fig(OUT / f"{name}.png", tight = True)

def small_tree(rows, features, y, classifier, name, label, impute = "median"):
    tree = DecisionTreeClassifier(max_depth = 3, min_samples_leaf = 10, class_weight = "balanced", random_state = 0) if classifier else DecisionTreeRegressor(max_depth = 3, min_samples_leaf = 10, random_state = 0)
    model = cm.pipeline(tree, scale = False, impute = impute).fit(rows[features], y)
    plt.figure(figsize = (20, 8))
    plot_tree(model[-1], feature_names = features, filled = True, rounded = True, fontsize = 8, precision = 2, class_names = ["no change", "change"] if classifier else None)
    plt.title(f"({name}) decision tree of depth 3 for {label}, trained on {rows['year'].min()}-{rows['year'].max()} (only to read the rules)")
    cp.save_fig(OUT / f"task_{name}_tree.png")
    print(f"({name}) rules of the depth-3 tree:")
    print(export_text(model[-1], feature_names = list(features), decimals = 2))

if __name__ == "__main__":
    # Task A
    year = cd.test_season(pa.df, pa.TARGET)
    value, window = final_setting("a", pa, year)
    title(f"(a) {pa.ALGORITHM} ({pa.PARAMETER} {value}, {window} seasons) that predicts {year}")
    rows = pa.training_seasons(year, window)
    if pa.DROP_OUTLIERS:
        rows = rows[~pa.outliers(rows, pa.FEATURES)]
    model = pa.make_model(value).fit(rows[pa.FEATURES], rows[pa.TARGET])
    imp = pd.Series(model[-1].feature_importances_, index = pa.FEATURES).sort_values()
    imp.round(4).to_csv(OUT / "task_a_forest_importance.csv")
    barh(imp, "importance (mean decrease in squared error, sums to 1)", "task_a_forest_importance", f"(a) random forest feature importance, trained on {rows['year'].min()}-{rows['year'].max()}")
    print("Most important features:")
    print(imp.sort_values(ascending = False).head(8).round(3).to_string())
    small_tree(rows, pa.FEATURES, rows[pa.TARGET], False, "a", "points %", pa.IMPUTER)
    
    # Task B
    year = cd.test_season(pb.df, pb.TARGET)
    value, window = final_setting("b", pb, year)
    title(f"(b) {pb.ALGORITHM} ({pb.PARAMETER} {value}, {window} seasons) that predicts {year}")
    rows = pb.training_seasons(year, window)
    if pb.DROP_OUTLIERS:
        rows = rows[~pb.outliers(rows, pb.FEATURES)]
    model = pb.make_model(value).fit(rows[pb.FEATURES], rows[pb.TRAIN_TARGET].astype(int))
    logit = model[-1].estimator_ if hasattr(model[-1], "estimator_") else model[-1]
    odds = pd.Series(np.exp(logit.coef_[0]), index = pb.FEATURES).sort_values()
    odds.round(3).to_csv(OUT / "task_b_odds_ratios.csv")
    barh(np.log(odds), "log of the odds ratio per +1 standard deviation (0 = no effect; > 0 = a change is more likely)", "task_b_odds_ratios", f"(b) logistic regression, trained on {rows['year'].min()}-{rows['year'].max()}")
    print("Biggest effects (odds of a coach change multiplied by, per +1 std of the feature):")
    print(odds[np.log(odds).abs().sort_values(ascending = False).index[:8]].round(2).to_string())
    small_tree(rows, pb.FEATURES, rows[pb.TRAIN_TARGET].astype(int), True, "b", "coach change", pb.IMPUTER)

    # Task C
    year = max(pc.known) + 1 if max(pc.df["year"]) in pc.known else int(max(pc.df["year"]))
    value, window = final_setting("c", pc, year)
    title(f"(c) {pc.ALGORITHM} ({pc.PARAMETER} {value}, {window} seasons) that predicts {year}")
    rows = pc.training_seasons(year, window)
    model = pc.make_model(value).fit(rows[pc.FEATURES], rows[pc.TARGET])
    imp = pd.Series(model[-1].feature_importances_, index = pc.FEATURES).sort_values()
    imp.round(4).to_csv(OUT / "task_c_forest_importance.csv")
    barh(imp, "importance (mean decrease in squared error, sums to 1)", "task_c_forest_importance", f"(c) random forest feature importance, trained on {rows['year'].min()}-{rows['year'].max()}")
    print("Most important features:")
    print(imp.sort_values(ascending = False).head(8).round(3).to_string())
    small_tree(rows, pc.FEATURES, rows[pc.TARGET], False, "c", "penalty minutes", pc.IMPUTER)
