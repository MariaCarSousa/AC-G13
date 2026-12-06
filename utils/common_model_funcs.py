import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore", category = ConvergenceWarning)  # Though the iterative imputer and the MLP warn when they stop at max_iter, the results are still used and evaluated

DEVELOPMENT_YEARS = list(range(1995, 2004))  # 1995 to 2003 for algo comparison; no 2004 data
TEST_YEARS = [2005, 2006, 2007, 2008, 2009]  # 2005 to 2009 for the final evaluation (seasons closest to the eventual test)
WINDOWS = [9, 7, 5, 3, 1]  # Training window widths
INNER_SEASONS = 5
SETTING_RULE = "most seasons above baseline"

class Resampled(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator, method = "smote", seed = 0):
        self.estimator, self.method, self.seed = estimator, method, seed

    def fit(self, X, y):
        X, y = resample(X, y, self.method, self.seed)
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.seconds = time.perf_counter() - self.start


def training_seasons(df, known, year, window, target = None):
    before = [y for y in known if y < year][-window:]
    rows = df[df["year"].isin(before)]
    return rows if target is None else rows[rows[target].notna()]

def choose_setting(summary, better_col):
    # Selects those better than the baseline in most seasons + the one among those that has the smallest variance
    most = summary[better_col].max()
    candidates = summary[summary[better_col] == most]
    return candidates["variance"].idxmin(), list(candidates.index), most

def choose_before(year, known, settings, season_score, baseline_score, higher_is_better = False, inner = INNER_SEASONS):
    inner_years = [y for y in known if y < year][-inner:]
    rows = []
    for s in settings:
        scores = np.array([season_score(y, s) for y in inner_years])
        base = np.array([baseline_score(y) for y in inner_years])
        better = scores > base if higher_is_better else scores < base
        rows.append({"setting": s, "mean": scores.mean(), "variance": scores.var(ddof = 1) if len(scores) > 1 else 0.0, "seasons_better_than_baseline": int(better.sum())})
    summary = pd.DataFrame(rows).set_index("setting")
    if SETTING_RULE == "best mean":
        return (summary["mean"].idxmax() if higher_is_better else summary["mean"].idxmin()), summary
    best, _, _ = choose_setting(summary, "seasons_better_than_baseline")
    return best, summary

def writable_copy(X):
    return np.array(X, dtype = float)

class ScaledKNNImputer(TransformerMixin, BaseEstimator):
    def __init__(self, n_neighbors = 10):
        self.n_neighbors = n_neighbors

    def fit(self, X, y = None):
        X = writable_copy(X)
        self.scaler_ = StandardScaler().fit(X)
        self.imputer_ = KNNImputer(n_neighbors = self.n_neighbors, keep_empty_features = True).fit(self.scaler_.transform(X))
        return self

    def transform(self, X):
        filled = self.scaler_.inverse_transform(self.imputer_.transform(self.scaler_.transform(writable_copy(X))))
        return np.nan_to_num(filled, nan = 0.0)

def make_miss_vals_filler(kind = "median"):
    if kind == "iterative":
        return make_pipeline(FunctionTransformer(writable_copy), IterativeImputer(max_iter = 10, random_state = 0, keep_empty_features = True))
    if kind == "knn":
        return ScaledKNNImputer(n_neighbors = 10)
    return SimpleImputer(strategy = "median", keep_empty_features = True)

def pipeline(estimator, scale = True, impute = "median"):
    # Fill missing values, scale if needed, then make pipeline
    steps = [make_miss_vals_filler(impute)] + ([StandardScaler()] if scale else []) + [estimator]
    return make_pipeline(*steps)

def smote(X, y, k = 5, seed = 0):
    X, y = np.asarray(X, dtype = float), np.asarray(y)
    if (y == 1).sum() < 2 or (y == 1).sum() >= (y == 0).sum():
        return X, y
    return SMOTE(k_neighbors = min(k, int((y == 1).sum()) - 1), random_state = seed).fit_resample(X, y)

def resample(X, y, method, seed = 0):
    rng = np.random.default_rng(seed)
    X, y = np.asarray(X, dtype = float), np.asarray(y)
    rare, common = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if method == "under": # drop random rows of the COMMON class
        keep = np.concatenate([rare, rng.choice(common, size = len(rare), replace = False)])
    elif method == "over": # repear random rows of the RARE class
        keep = np.concatenate([common, rare, rng.choice(rare, size = len(common) - len(rare), replace = True)])
    elif method == "smote": # SMOTE, aka create new rows of the rare class by interpolating between neighbors, until boths classes have the same size
        return smote(X, y, seed = seed)
    else:
        return X, y
    return X[keep], y[keep]

def score(model, X):
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, 1]
        except AttributeError:
            pass
    return model.decision_function(X)
