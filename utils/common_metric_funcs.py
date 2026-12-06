import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score


def mae(real, pred):
    return float(np.mean(np.abs(np.asarray(pred, dtype = float) - np.asarray(real, dtype = float))))

def rmse(real, pred):
    return float(np.sqrt(np.mean((np.asarray(pred, dtype = float) - np.asarray(real, dtype = float)) ** 2)))

def spearman(real, pred):
    return float(spearmanr(pred, real).statistic) # type: ignore

def top_k(prob, k):
    pred = np.zeros(len(prob), dtype = int)
    pred[np.argsort(-np.asarray(prob), kind = "stable")[:k]] = 1
    return pred

def classification(real, pred, prob = None):
    real, pred = np.asarray(real).astype(int), np.asarray(pred).astype(int)
    tp, fp, fn = int(((pred == 1) & (real == 1)).sum()), int(((pred == 1) & (real == 0)).sum()), int(((pred == 0) & (real == 1)).sum())
    out = {"tp": tp, "fp": fp, "fn": fn, "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else 0.0, "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0}
    if prob is not None:
        both = len(set(real)) == 2
        out["auc"] = float(roc_auc_score(real, prob)) if both else np.nan 
        out["average_precision"] = float(average_precision_score(real, prob)) if both else np.nan
    return out

def bootstrap(per_item, statistic, n = 1000, seed = 0, group = "season"):
    rng = np.random.default_rng(seed)
    return np.array([statistic(per_item.groupby(group).sample(frac = 1, replace = True, random_state = rng.integers(10**9))) for _ in range(n)])

def ranking_groups(season, level = "given"):
    if level == "given":
        return season["ranking_group"]
    if level == "conference":
        return season["conference"].fillna(season["league"] + " (all teams)")
    return season["league"] + " (all teams)"

def rank_0_to_1(season, group, score, tie_break):
    s = season.assign(group = group, score = score)
    s = s.sort_values(["score"] + tie_break, ascending = False)
    rank = s.groupby("group").cumcount()
    teams = s.groupby("group")["team_id"].transform("count")
    return (rank / (teams - 1)).reindex(season.index)

def real_rank(season, level = "given", target = "points_%"):
    return rank_0_to_1(season, ranking_groups(season, level), season[target], ["wins", "goal_difference"])

def predicted_rank(season, level, pred):
    tie = season.assign(tie = season["last_season_points_%"].fillna(0))
    return rank_0_to_1(tie, ranking_groups(season, level), pred, ["tie"])

def rank_error(test, pred, level = "given"):
    return (predicted_rank(test, level, pred) - real_rank(test, level)).abs().mean()

def standings_mae(test, pred, target = "points_%"):
    return mae(test[target] * 2 * test["games"], pred * 2 * test["games"])

def spearman_by_group(test, pred, level = "given", target = "points_%"):
    s = test.assign(pred = pred, group = ranking_groups(test, level))
    return s.groupby("group").apply(lambda g: g["pred"].corr(g[target], method = "spearman") if g["pred"].nunique() > 1 else np.nan, include_groups = False).mean()
