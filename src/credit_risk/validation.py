"""Discrimination, calibration and stability metrics.

Scores are interpreted as *risk* scores: larger means more likely to default.
Pass ``-score`` for a scorecard where high points mean low risk.
"""

import numpy as np
import pandas as pd
from scipy import stats

from ._checks import binary_and_score, probability


def roc_curve(y_true, score):
    """False and true positive rates at every distinct threshold."""
    y, s = binary_and_score(y_true, score)
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    last = np.r_[np.where(np.diff(s))[0], y.size - 1]
    tps = np.cumsum(y)[last]
    fps = last + 1 - tps
    return pd.DataFrame({"threshold": np.r_[np.inf, s[last]],
                         "fpr": np.r_[0, fps / fps[-1]],
                         "tpr": np.r_[0, tps / tps[-1]]})


def auc(y_true, score):
    """Area under the ROC curve via the Mann-Whitney statistic (handles ties)."""
    y, s = binary_and_score(y_true, score)
    ranks = stats.rankdata(s)
    n1 = y.sum()
    n0 = y.size - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def gini(y_true, score):
    return 2 * auc(y_true, score) - 1


def ks_statistic(y_true, score):
    """Maximum distance between the cumulative distributions of bads and goods."""
    curve = roc_curve(y_true, score)
    return float((curve["tpr"] - curve["fpr"]).abs().max())


def classification_report(y_true, score, threshold):
    """Confusion matrix counts and derived rates at a cut-off."""
    y, s = binary_and_score(y_true, score)
    pred = s >= threshold
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision,
            "recall": recall, "specificity": tn / (tn + fp),
            "accuracy": (tp + tn) / y.size,
            "f1": 2 * precision * recall / (precision + recall) if tp else 0.0}


def brier_score(y_true, pd_values):
    y, p = binary_and_score(y_true, pd_values)
    return float(np.mean((p - y) ** 2))


def psi(expected, actual, bins=10, epsilon=1e-4):
    """Population Stability Index; also used per variable (CSI).

    Numeric inputs are cut at the quantiles of ``expected``. Common rules of
    thumb: below 0.10 stable, 0.10 to 0.25 watch, above 0.25 significant shift.
    """
    e, a = pd.Series(expected).dropna(), pd.Series(actual).dropna()
    if e.empty or a.empty:
        raise ValueError("expected and actual need observations")
    if pd.api.types.is_numeric_dtype(e) and e.nunique() > bins:
        inner = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1))[1:-1])
        edges = np.r_[-np.inf, inner, np.inf]
        e, a = pd.cut(e, edges), pd.cut(a, edges)
    share_e = e.value_counts(normalize=True)
    share_a = a.value_counts(normalize=True)
    keys = share_e.index.union(share_a.index)
    pe = share_e.reindex(keys, fill_value=0).clip(lower=epsilon).to_numpy(dtype=float)
    pa = share_a.reindex(keys, fill_value=0).clip(lower=epsilon).to_numpy(dtype=float)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def hosmer_lemeshow(y_true, pd_values, groups=10):
    """Goodness-of-fit chi-square across PD quantile groups."""
    y, p = binary_and_score(y_true, pd_values)
    probability(p, allow_zero=True)
    g = pd.qcut(p, groups, labels=False, duplicates="drop")
    t = pd.DataFrame({"g": g, "y": y, "p": p}).groupby("g").agg(
        n=("y", "size"), observed=("y", "sum"), expected=("p", "sum"))
    mean_p = t["expected"] / t["n"]
    chi2 = float(((t["observed"] - t["expected"]) ** 2 / (t["expected"] * (1 - mean_p))).sum())
    dof = max(len(t) - 2, 1)
    return {"statistic": chi2, "dof": dof, "p_value": float(stats.chi2.sf(chi2, dof))}


def binomial_test(defaults, n, pd_estimate):
    """One-sided exact test. A small p-value indicates PD is underestimated."""
    _check_counts(defaults, n)
    probability(pd_estimate)
    return float(stats.binom.sf(defaults - 1, n, pd_estimate))


def jeffreys_test(defaults, n, pd_estimate):
    """Bayesian test with Jeffreys prior. Small p-value: PD is underestimated."""
    _check_counts(defaults, n)
    probability(pd_estimate)
    return float(stats.beta.cdf(pd_estimate, defaults + 0.5, n - defaults + 0.5))


def traffic_light(p_value, amber=0.05, red=0.01):
    if not 0 <= red <= amber <= 1:
        raise ValueError("need 0 <= red <= amber <= 1")
    return "red" if p_value < red else "amber" if p_value < amber else "green"


def backtest_grades(summary):
    """Add binomial and Jeffreys results to a table with n, defaults and mean_pd."""
    out = summary.copy()
    args = list(zip(out["defaults"], out["n"], out["mean_pd"]))
    out["binomial_p"] = [binomial_test(int(d), int(n), p) for d, n, p in args]
    out["jeffreys_p"] = [jeffreys_test(int(d), int(n), p) for d, n, p in args]
    out["light"] = [traffic_light(p) for p in out["jeffreys_p"]]
    return out


def somers_d(realised, predicted):
    """Somers' D of predictions given realised values, for LGD and CCF ranking.

    Pairs tied on the realised value are excluded from the denominator.
    Computed exactly in O(n^2) time, vectorised in blocks.
    """
    x = np.asarray(realised, dtype=float)
    y = np.asarray(predicted, dtype=float)
    if x.shape != y.shape or x.ndim != 1 or x.size < 2:
        raise ValueError("need two 1-D arrays of equal length >= 2")
    num = den = 0.0
    for start in range(0, x.size, 1000):
        dx = np.sign(x[start:start + 1000, None] - x)
        dy = np.sign(y[start:start + 1000, None] - y)
        num += float((dx * dy).sum())
        den += float((dx != 0).sum())
    if den == 0:
        raise ValueError("realised values are all equal")
    return num / den


def _check_counts(defaults, n):
    if n <= 0 or not 0 <= defaults <= n:
        raise ValueError("need n > 0 and 0 <= defaults <= n")
