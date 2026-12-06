import importlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category = ConvergenceWarning)

from utils import common_data_funcs as cd
from utils import common_plot_funcs as cp
from utils.separators import section, title, nl

title("Feature selection")

OUT = cd.out_dir("data_preparation", "feature_selection")
cp.set_theme()
SELECTION_YEARS = list(range(1995, 2000))
VALIDATION_YEARS = [2000, 2001, 2002, 2003]
MODULES = {"A": "src.predictions.predict_a", "B": "src.predictions.predict_b", "C": "src.predictions.predict_c"}


def mean_score(task, features, years):
    return np.mean([task.fs_score(y, list(features))[0] for y in years])

def filter_features(task, name):
    # Spearman instead of Pearson (robust to outliers)
    rows = task.df[task.df["year"].isin(SELECTION_YEARS) & task.df[task.FS_TARGET].notna()]
    target = rows[task.FS_TARGET].astype(float)
    rho = rows[task.CANDIDATES].corrwith(target, method = "spearman").abs().dropna()
    keep = rho[rho >= 0.05].sort_values(ascending = False)
    corr = rows[keep.index].corr(method = "spearman").abs()
    chosen, redundant = [], []
    for f in keep.index:
        twins = [g for g in chosen if corr.loc[f, g] > 0.8]
        if twins:
            redundant.append({"removed": f, "kept_instead": twins[0], "spearman_between": corr.loc[f, twins[0]], "spearman_removed_target": rho[f], "spearman_kept_target": rho[twins[0]]})
        else:
            chosen.append(f)
    weak = rho[rho < 0.05].sort_values()
    pd.DataFrame(redundant).round(3).to_csv(OUT / f"task_{name}_redundant_removed.csv", index = False)
    weak.round(3).rename("abs_spearman_target").to_csv(OUT / f"task_{name}_weak_removed.csv")
    print(f"  Features emoved as redundant (|Spearman| > 0.8 with a kept feature): {[r['removed'] for r in redundant]}")
    print(f"  Features removed as unrelated to the target (|Spearman| < 0.05): {list(weak.index)}")
    return chosen, rho


def forward_selection(task, name, candidates):
    # Stops when adding a feature does no longer improve the score
    chosen, history = [], []
    best = np.inf if task.FS_LOWER_IS_BETTER else -np.inf
    while len(chosen) < len(candidates):
        tries = {f: mean_score(task, chosen + [f], SELECTION_YEARS) for f in candidates if f not in chosen}
        f, s = (min if task.FS_LOWER_IS_BETTER else max)(tries.items(), key = lambda kv: kv[1])
        improved = s < best if task.FS_LOWER_IS_BETTER else s > best
        if not improved:
            break
        chosen.append(f)
        best = s
        history.append((len(chosen), f, s))
        print(f"  {f:50s} {task.FS_METRIC} {s:.4f}")
    return chosen, pd.DataFrame(history, columns = ["features", "added", "score"])


if __name__ == "__main__":
    selected = sys.argv[1:] or list(MODULES)
    summary_rows, chosen_sets = [], {}
    for name in selected:
        task = importlib.import_module(MODULES[name])
        section(f"Feature selection, task {name}: {task.FS_METRIC} of the final algorithm")
        filt, rho = filter_features(task, name)
        print(f"Filter: {len(filt)} of {len(task.CANDIDATES)} features kept")
        nl()
        print("Forward selection on all the features:")
        fwd, _ = forward_selection(task, name, task.CANDIDATES)
        nl()
        print("Filter and forward selection (combined):")
        both, history = forward_selection(task, name, filt)
        nl()

        fig, axes = plt.subplots(1, 2, figsize = (16, 8))
        order = rho.sort_values()
        order.plot.barh(ax = axes[0], color = ["#C44E52" if f in filt else "#8C8C8C" for f in order.index])
        axes[0].axvline(0.05, color = "k", ls = "--", lw = 1)
        axes[0].set(title = f"({name}) filter: |Spearman| with the target, {SELECTION_YEARS[0]}-{SELECTION_YEARS[-1]} (red = kept)", xlabel = "|Spearman|")
        axes[1].plot(history["features"], history["score"], marker = "o")
        for _, r in history.iterrows():
            axes[1].annotate(r["added"], (r["features"], r["score"]), fontsize = 7, rotation = 20)
        axes[1].set(title = f"({name}) forward selection on the filter's features", xlabel = "number of features", ylabel = task.FS_METRIC)
        cp.save_fig(OUT / f"task_{name}.png")
        nl()

        for set_name, feats in [("all", task.CANDIDATES), ("filter", filt), ("forward", fwd), ("filter + forward", both), ("current (in the task script)", task.FEATURES)]:
            per = [task.fs_score(y, list(feats)) for y in VALIDATION_YEARS]
            m, base = np.array([p[0] for p in per]), np.array([p[1] for p in per])
            better = (m < base).sum() if task.FS_LOWER_IS_BETTER else (m > base).sum()
            summary_rows.append({"task": name, "features": set_name, "n": len(feats), "selection_score": mean_score(task, feats, SELECTION_YEARS), "validation_score": m.mean(), "validation_variance": m.var(ddof = 1), "validation_seasons_better_than_baseline": int(better), "metric": task.FS_METRIC})
        chosen_sets[name] = {"filter": filt, "forward": fwd, "filter + forward": both}

    summary = pd.DataFrame(summary_rows)
    pd.set_option("display.width", 250)
    section(f"Feature sets: selection seasons {SELECTION_YEARS[0]}-{SELECTION_YEARS[-1]} vs validation seasons {VALIDATION_YEARS[0]}-{VALIDATION_YEARS[-1]}")
    print(summary.round(4).to_string(index = False))
    tag = "_".join(selected)
    summary.round(4).to_csv(OUT / f"summary_{tag}.csv", index = False)
    pd.DataFrame([(t, s, len(f), ", ".join(f)) for t, sets in chosen_sets.items() for s, f in sets.items()], columns = ["task", "method", "n", "features"]).to_csv(OUT / f"chosen_features_{tag}.csv", index = False)
    nl()
    print(f"Saved {cd.rel(OUT)}/summary_{tag}.csv, chosen_features_{tag}.csv, task_*_redundant_removed.csv and the plots")
    print("--> The task scripts use the set with the best validation score (copied into its FEATURES).")
    nl()
