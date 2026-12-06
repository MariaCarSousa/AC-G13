import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.predictions import predict_a as pa
from src.predictions import predict_b as pb
from src.predictions import predict_c as pc
from utils import common_data_funcs as cd
from utils import common_metric_funcs as cmet
from utils import common_model_funcs as cm
from utils import common_plot_funcs as cp
from utils.separators import section, title, nl

OUT = cd.out_dir("model_evaluation", "final_models")
COMPARE = cd.OUTPUT / "model_evaluation"
cp.set_theme()
pd.set_option("display.width", 220)
LEARNING_SIZES = [1, 2, 3, 5, 7, 9]

title("Final model evaluation")

def interval(diffs, observed, unit, better_when_negative = True):
    low, high = np.percentile(diffs, [2.5, 97.5])
    share = (diffs < 0).mean() if better_when_negative else (diffs > 0).mean()
    print(f"  model - baseline {observed:+.4f} {unit}, 95% interval [{low:+.4f}, {high:+.4f}], model better in {share:.0%} of the resamples")
    return {"difference": observed, "low_95": low, "high_95": high, "share_of_resamples_model_better": share}

# Task A
def evaluate_a():
    section("Task A: final model on the test seasons 2005 to 2009")
    over = []
    rng = np.random.default_rng(0)
    for level, name, suffix in pa.LEVELS.values():
        rows, per_team = [], []
        for year in cm.TEST_YEARS:
            with cm.Timer() as t:
                test, pred, base, (value, window) = pa.predict_final(year, level)
            random_rank = np.mean([pa.rank_error(test, pd.Series(rng.random(len(test)), index = test.index), level) for _ in range(200)])
            rows.append({"test_season": year, pa.PARAMETER: value, "window": window, "rank_error": pa.rank_error(test, pred, level), "rank_error_baseline": pa.rank_error(test, base, level), "rank_error_random_order": random_rank, "mae": pa.mae(test, pred), "mae_baseline": pa.mae(test, base), "spearman": pa.spearman_by_group(test, pred, level), "spearman_baseline": pa.spearman_by_group(test, base, level), "seconds_choose_fit_predict": t.seconds})
            real = pa.real_rank(test, level)
            per_team.append(pd.DataFrame({"season": year, "model": (pa.predicted_rank(test, level, pred) - real).abs(), "baseline": (pa.predicted_rank(test, level, base) - real).abs(), "model_points": ((pred - test[pa.TARGET]) * 2 * test["games"]).abs(), "baseline_points": ((base - test[pa.TARGET]) * 2 * test["games"]).abs()}))
            if level == "given":
                train = pa.training_seasons(year, window)
                if pa.DROP_OUTLIERS:
                    train = train[~pa.outliers(train, pa.FEATURES)]
                fitted = pd.Series(pa.make_model(value).fit(train[pa.FEATURES], train[pa.TARGET]).predict(train[pa.FEATURES]), index = train.index)
                fitted = pa.BLEND * fitted + (1 - pa.BLEND) * train["last_season_points_%"].fillna(train[pa.TARGET].mean())
                over.append({"test_season": year, "training_mae": pa.mae(train, fitted), "test_mae": pa.mae(test, pred)})
        res = pd.DataFrame(rows)
        res["better_than_baseline"] = res["mae"] < res["mae_baseline"]
        res.round(4).to_csv(OUT / f"task_a_per_season{suffix}.csv", index = False)
        print(f"1. Measures per season, {name} ranking (setting chosen on the 5 seasons before each one)")
        print(res.round(3).to_string(index = False))
        print(f"Mean: rank error {res['rank_error'].mean():.3f} (baseline {res['rank_error_baseline'].mean():.3f}, random order {res['rank_error_random_order'].mean():.3f}); MAE {res['mae'].mean():.2f} standings points per team (baseline {res['mae_baseline'].mean():.2f}); Spearman within each group {res['spearman'].mean():.3f} (baseline {res['spearman_baseline'].mean():.3f}); better than the baseline in {res['better_than_baseline'].sum()} of {len(res)} seasons")
        nl()

        print(f"2. Bootstrap 95% interval, {name} ranking (teams resampled within each season)")
        per_team = pd.concat(per_team)
        per_team.to_csv(OUT / f"task_a_per_team{suffix}.csv", index = False)
        print("Rank error (0 to 1):")
        ci = [{"measure": "rank error", **interval(cmet.bootstrap(per_team, lambda s: s["model"].mean() - s["baseline"].mean()), per_team["model"].mean() - per_team["baseline"].mean(), "")}]
        print("MAE (standings points per team):")
        ci.append({"measure": "MAE", **interval(cmet.bootstrap(per_team, lambda s: s["model_points"].mean() - s["baseline_points"].mean()), per_team["model_points"].mean() - per_team["baseline_points"].mean(), "points")})
        pd.DataFrame(ci).round(4).to_csv(OUT / f"task_a_bootstrap{suffix}.csv", index = False)
        nl()
        if level == "given":
            division = res

    print("3. Overfitting: training seasons vs predicted season (division ranking)")
    over = pd.DataFrame(over)
    print(over.round(2).to_string(index = False))
    print(f"--> Mean gap {over['test_mae'].mean() - over['training_mae'].mean():+.2f} points per team: the predicted season is harder than the training seasons (compare_a.py, algorithm behavior: the gap grows as the leaves get smaller).")
    over.round(4).to_csv(OUT / "task_a_overfitting.csv", index = False)
    nl()

    value = pa.FS_SETTING[0]
    print(f"4. Learning curve (development seasons 1995-2003, {pa.PARAMETER} {value})")
    lc = []
    for size in LEARNING_SIZES:
        tr, va = [], []
        for year in [y for y in cm.DEVELOPMENT_YEARS if y in pa.known]:
            train, test = pa.training_seasons(year, size), pa.df[pa.df["year"] == year]
            if pa.DROP_OUTLIERS:
                train = train[~pa.outliers(train, pa.FEATURES)]
            m = pa.make_model(value).fit(train[pa.FEATURES], train[pa.TARGET])
            tr.append(pa.mae(train, pa.BLEND * pd.Series(m.predict(train[pa.FEATURES]), index = train.index) + (1 - pa.BLEND) * train["last_season_points_%"].fillna(train[pa.TARGET].mean())))
            va.append(pa.mae(test, pa.predict(year, size, value)[1]))
        lc.append({"training_seasons": size, "training_rows": len(train), "training_mae": np.mean(tr), "validation_mae": np.mean(va)})
    lc = pd.DataFrame(lc)
    print(lc.round(3).to_string(index = False))
    lc.round(4).to_csv(OUT / "task_a_learning_curve.csv", index = False)
    nl()
    return division, lc, "MAE (standings points per team)"

# Task B
def evaluate_b():
    section("Task B: final model on the test seasons 2005 to 2009")
    rows, per_team, over = [], [], []
    for year in cm.TEST_YEARS:
        with cm.Timer() as t:
            test, prob, pred, k, (value, window) = pb.predict_final(year)
        s = pb.scores(test, prob, pred, k)
        rows.append({"test_season": year, pb.PARAMETER: value, "window": window, "k": k, **{c: s[c] for c in ["real_changes", "tp", "fp", "fn", "auc", "average_precision", "f1", "random_k_f1"]}, "seconds_choose_fit_predict": t.seconds})
        y = test[pb.TARGET].astype(int).values
        per_team.append(pd.DataFrame({"season": year, "y": y, "pred": pred, "right": (y == 1) & (pred == 1)}))
        train = pb.training_seasons(year, window)
        if pb.DROP_OUTLIERS:
            train = train[~pb.outliers(train, pb.FEATURES)]
        m = pb.make_model(value).fit(train[pb.FEATURES], train[pb.TRAIN_TARGET].astype(int))
        over.append({"test_season": year, "training_auc": cmet.classification(train[pb.TARGET].astype(int), np.zeros(len(train)), cm.score(m, train[pb.FEATURES]))["auc"], "test_auc": s["auc"]})
    res = pd.DataFrame(rows)
    res["auc_above_random"] = res["auc"] > 0.5
    res.round(4).to_csv(OUT / "task_b_per_season.csv", index = False)

    print("1. Measures per season (setting chosen on the 5 seasons before each one)")
    print(res.round(3).to_string(index = False))
    tp, fp, fn = res["tp"].sum(), res["fp"].sum(), res["fn"].sum()
    changes, teams = res["real_changes"].sum(), sum(len(pb.df[pb.df["year"] == y]) for y in cm.TEST_YEARS)
    random_tp = sum(r["k"] * r["real_changes"] / len(pb.df[pb.df["year"] == r["test_season"]]) for _, r in res.iterrows())
    print(f"Total: {tp} of {changes} changes caught with {res['k'].sum()} teams flagged; precision {tp / (tp + fp):.3f}, recall {tp / (tp + fn):.3f}, F1 {2 * tp / (2 * tp + fp + fn):.3f}")
    print(f"Baselines: k random teams catch {random_tp:.1f} on average (F1 {2 * random_tp / (res['k'].sum() + changes):.3f}); every team flagged: F1 {2 * changes / (teams + changes):.3f}; mean AUC {res['auc'].mean():.3f} (random 0.5), above 0.5 in {res['auc_above_random'].sum()} of {len(res)} seasons")
    nl()

    print("2. Bootstrap 95% interval of F1 - F1 of k random teams (teams resampled within each season)")
    per_team = pd.concat(per_team)
    per_team.to_csv(OUT / "task_b_per_team.csv", index = False)

    def f1_vs_random(sample):
        g = sample.groupby("season").agg(right = ("right", "sum"), predicted = ("pred", "sum"), changes = ("y", "sum"), teams = ("y", "size"))
        random_right = (g["predicted"] * g["changes"] / g["teams"]).sum()
        total = g["predicted"].sum() + g["changes"].sum()
        return 2 * g["right"].sum() / total - 2 * random_right / total

    ci = interval(cmet.bootstrap(per_team, f1_vs_random), f1_vs_random(per_team), "F1", better_when_negative = False)
    pd.DataFrame([{"measure": "F1 - random k teams", **ci}]).round(4).to_csv(OUT / "task_b_bootstrap.csv", index = False)
    nl()

    print("3. Overfitting: training seasons vs predicted season")
    over = pd.DataFrame(over)
    print(over.round(3).to_string(index = False))
    over.round(4).to_csv(OUT / "task_b_overfitting.csv", index = False)
    nl()

    print("4. Learning curve (development seasons 1995-2003)")
    lc = []
    value = pb.FS_SETTING[0]
    for size in LEARNING_SIZES:
        tr, va = [], []
        for year in [y for y in cm.DEVELOPMENT_YEARS if y in pb.known]:
            test, prob, pred, k = pb.predict(year, size, value)
            va.append(pb.scores(test, prob, pred, k)["auc"])
            train = pb.training_seasons(year, size)
            if pb.DROP_OUTLIERS:
                train = train[~pb.outliers(train, pb.FEATURES)]
            m = pb.make_model(value).fit(train[pb.FEATURES], train[pb.TRAIN_TARGET].astype(int))
            tr.append(cmet.classification(train[pb.TARGET].astype(int), np.zeros(len(train)), cm.score(m, train[pb.FEATURES]))["auc"])
        lc.append({"training_seasons": size, "training_rows": len(train), "training_auc": np.mean(tr), "validation_auc": np.mean(va)})
    lc = pd.DataFrame(lc)
    print(lc.round(3).to_string(index = False))
    lc.round(4).to_csv(OUT / "task_b_learning_curve.csv", index = False)
    nl()
    return res, lc.rename(columns = {"training_auc": "training_mae", "validation_auc": "validation_mae"}), "AUC (higher is better)"

# Task C
def evaluate_c():
    section("Task C: final model on the test seasons 2005 to 2009")
    rows, per_player, over = [], [], []
    for year in cm.TEST_YEARS:
        with cm.Timer() as t:
            test, pred, base, (value, window) = pc.predict_final(year)
        s, b = pc.scores(test, pred), pc.scores(test, base)
        three = test["last_3_seasons_pim"].fillna(base)
        rows.append({"test_season": year, pc.PARAMETER: value, "window": window, "players": len(test), "mae": s["mae"], "mae_baseline": b["mae"], "mae_mean_last_3_seasons": cmet.mae(test[pc.TARGET], three), "rmse": s["rmse"], "rmse_baseline": b["rmse"], "spearman": s["spearman"], "spearman_baseline": b["spearman"], "mae_flyers": s["mae_phi"], "mae_flyers_baseline": b["mae_phi"], "seconds_choose_fit_predict": t.seconds})
        per_player.append(pd.DataFrame({"season": year, "model": (pred - test[pc.TARGET]).abs(), "baseline": (base - test[pc.TARGET]).abs()}))
        train = pc.training_seasons(year, window)
        fitted = np.clip(pc.make_model(value).fit(train[pc.FEATURES], train[pc.TARGET]).predict(train[pc.FEATURES]), 0, None)
        over.append({"test_season": year, "training_mae": cmet.mae(train[pc.TARGET], fitted), "test_mae": s["mae"]})
    res = pd.DataFrame(rows)
    res["better_than_baseline"] = res["mae"] < res["mae_baseline"]
    res.round(4).to_csv(OUT / "task_c_per_season.csv", index = False)
    print("1. Measures per season (setting chosen on the 5 seasons before each one)")
    print(res.round(3).to_string(index = False))
    print(f"Mean: MAE {res['mae'].mean():.2f} penalty minutes per player (baseline {res['mae_baseline'].mean():.2f}, mean of the last 3 seasons {res['mae_mean_last_3_seasons'].mean():.2f}); Spearman {res['spearman'].mean():.3f} (baseline {res['spearman_baseline'].mean():.3f}); Flyers MAE {res['mae_flyers'].mean():.2f} (baseline {res['mae_flyers_baseline'].mean():.2f})")
    nl()

    print("2. Bootstrap 95% interval of the MAE (players resampled within each season)")
    per_player = pd.concat(per_player)
    per_player.to_csv(OUT / "task_c_per_player.csv", index = False)
    ci = interval(cmet.bootstrap(per_player, lambda s: s["model"].mean() - s["baseline"].mean()), per_player["model"].mean() - per_player["baseline"].mean(), "penalty minutes")
    pd.DataFrame([{"measure": "MAE", **ci}]).round(4).to_csv(OUT / "task_c_bootstrap.csv", index = False)
    nl()

    print("3. Overfitting: training seasons vs predicted season")
    over = pd.DataFrame(over)
    print(over.round(2).to_string(index = False))
    over.round(4).to_csv(OUT / "task_c_overfitting.csv", index = False)
    nl()

    print("4. Learning curve (development seasons 1995-2003)")
    lc = []
    value = pc.FS_SETTING[0]
    for size in LEARNING_SIZES:
        tr, va = [], []
        for year in [y for y in cm.DEVELOPMENT_YEARS if y in pc.known]:
            train, test = pc.training_seasons(year, size), pc.season(year)
            m = pc.make_model(value).fit(train[pc.FEATURES], train[pc.TARGET])
            tr.append(cmet.mae(train[pc.TARGET], np.clip(m.predict(train[pc.FEATURES]), 0, None)))
            va.append(cmet.mae(test[pc.TARGET], np.clip(m.predict(test[pc.FEATURES]), 0, None)))
        lc.append({"training_seasons": size, "training_rows": len(train), "training_mae": np.mean(tr), "validation_mae": np.mean(va)})
    lc = pd.DataFrame(lc)
    print(lc.round(3).to_string(index = False))
    lc.round(4).to_csv(OUT / "task_c_learning_curve.csv", index = False)
    nl()
    return res, lc, "MAE (penalty minutes per player)"

def read(path):
    full = COMPARE / path
    return pd.read_csv(full) if full.exists() else pd.DataFrame()

def experiment_log(results):
    rows = []
    fs = cd.PREPARED / "feature_selection"
    for task, metric, better, mod in [("a", "mae", min, pa), ("b", "auc", max, pb), ("c", "mae", min, pc)]:
        alg = read(f"compare_{task}/algorithms_summary.csv")
        if not alg.empty:
            alg = alg.set_index(alg.columns[0])
            models = alg[~alg.index.str.startswith("Baseline")]
            git = f"{metric}_with_git_setting"
            if git in models.columns:
                rows.append({"task": task, "step": "algorithms with the settings of the first comparison (git)", "result": f"best {metric.upper()} {better(models[git]):.3f} ({models[git].idxmin() if better is min else models[git].idxmax()})", "decision": "tune the main hyper-parameter of each one"})
            rows.append({"task": task, "step": "each algorithm at the best value of its parameter", "result": f"best {metric.upper()} {better(models[metric]):.3f} ({models[metric].idxmin() if better is min else models[metric].idxmax()})", "decision": "final algorithm: " + mod.ALGORITHM})
        decisions = {"imputation_study.csv": ("filling missing values", f"kept: {mod.IMPUTER}"), "imbalance_study.csv": ("imbalance treatments", f"kept: {getattr(mod, 'BALANCE', '')}"), "outlier_study.csv": ("outliers", "kept: outliers removed" if getattr(mod, "DROP_OUTLIERS", False) else "kept: all the training rows (the outliers are real seasons and removing them did not help)"), "target_study.csv": ("target transformation", "kept: the target as it is (the log target did not help)"), "treatments_together.csv": ("treatments together", "")}
        for name, (label, decision) in decisions.items():
            t = read(f"compare_{task}/{name}")
            if t.empty:
                continue
            t = t.set_index(t.columns[0])
            col = next(c for c in ["auc", "mae"] if c in t.columns)
            result = "; ".join(f"{i}: {v:.3f}" for i, v in t[col].items())
            if name == "treatments_together.csv":
                together_won = t[col].iloc[-1] > t[col].iloc[0] if col == "auc" else t[col].iloc[-1] < t[col].iloc[0]
                decision = "kept: the treatments together" if together_won else "kept: the simple version (the combination did worse)"
            rows.append({"task": task, "step": label, "result": result, "decision": decision})
        files = sorted(fs.glob("summary_*.csv"), key = lambda f: f.stat().st_mtime)
        s = next((t for t in (pd.read_csv(f) for f in reversed(files)) if (t["task"].str.lower() == task).any()), pd.DataFrame())
        s = s[s["task"].str.lower() == task] if not s.empty else s
        if not s.empty:
            s = s[s["features"] != "current (in the task script)"].set_index("features")
            rows.append({"task": task, "step": "feature sets (validation seasons 2000-2003)", "result": "; ".join(f"{i} ({int(r['n'])}): {r['validation_score']:.3f}" for i, r in s.iterrows()), "decision": f"kept: {'all the candidates' if mod.FEATURES == mod.CANDIDATES else str(len(mod.FEATURES)) + ' features'} ({len(mod.FEATURES)})"})
        if task in results:
            res, _, _ = results[task]
            col, base = {"a": ("mae", "mae_baseline"), "b": ("auc", None), "c": ("mae", "mae_baseline")}[task]
            rows.append({"task": task, "step": "final model on the test seasons 2005-2009", "result": f"{col.upper()} {res[col].mean():.3f}" + (f" vs baseline {res[base].mean():.3f}" if base else " vs random 0.5"), "decision": "the predictions of the test season use this model"})
    log = pd.DataFrame(rows)
    log.to_csv(OUT / "experiment_log.csv", index = False)
    section("Experiment log")
    for task, part in log.groupby("task"):
        print(f"Task {task.upper()}:")
        for i, (_, r) in enumerate(part.iterrows(), start = 1):
            print(f"{i}. {r['step']}\n    {r['result']}\n    --> {r['decision']}")
        nl()

if __name__ == "__main__":
    tasks = sys.argv[1:] or ["a", "b", "c"]
    results = {t: {"a": evaluate_a, "b": evaluate_b, "c": evaluate_c}[t]() for t in tasks}
    fig, axes = plt.subplots(1, len(results), figsize = (6 * len(results), 4.5), squeeze = False)
    for ax, (task, (_, lc, label)) in zip(axes[0], results.items()):
        ax.plot(lc["training_seasons"], lc["training_mae"], marker = "o", label = "error on the training seasons")
        ax.plot(lc["training_seasons"], lc["validation_mae"], marker = "o", label = "error on the predicted season")
        ax.set(title = f"({task}) learning curve, 1995-2003", xlabel = "number of seasons used for training", ylabel = label)
        ax.legend()
    cp.save_fig(OUT / "learning_curves.png")
    nl()
    experiment_log(results)
