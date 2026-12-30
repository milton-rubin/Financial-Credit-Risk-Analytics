"""PD calibration and rating master scale."""

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

from ._checks import probability


def calibrate_to_central_tendency(pd_scores, target_rate):
    """Shift the log-odds intercept so the average PD equals ``target_rate``.

    Ranking order is preserved. Returns ``(calibrated_pd, shift)``.
    """
    p = probability(pd_scores)
    probability(target_rate, "target_rate")
    lo = logit(np.clip(p, 1e-12, 1 - 1e-12))
    shift = brentq(lambda s: expit(lo + s).mean() - float(target_rate), -40, 40)
    return expit(lo + shift), float(shift)


def apply_shift(pd_scores, shift):
    """Apply a log-odds shift estimated on the calibration sample to other data."""
    p = np.clip(probability(pd_scores, allow_zero=True), 1e-12, 1 - 1e-12)
    return expit(logit(p) + shift)


def master_scale(pd_values, bounds=(0.01, 0.02, 0.04, 0.08, 0.16, 0.32), labels=None):
    """Assign PDs to rating grades delimited by upper ``bounds``."""
    p = probability(pd_values, allow_zero=True)
    if list(bounds) != sorted(set(bounds)):
        raise ValueError("bounds must be strictly increasing")
    labels = labels or [f"R{i + 1}" for i in range(len(bounds) + 1)]
    if len(labels) != len(bounds) + 1:
        raise ValueError("need one label more than bounds")
    idx = np.searchsorted(bounds, p, side="left")
    return pd.Categorical.from_codes(idx, categories=labels, ordered=True)


def grade_summary(pd_values, defaults, grades):
    """Observed default rate against average PD for each grade."""
    df = pd.DataFrame({"grade": grades, "pd": pd_values, "default": defaults})
    out = df.groupby("grade", observed=True).agg(
        n=("default", "size"), defaults=("default", "sum"), mean_pd=("pd", "mean"))
    out["default_rate"] = out["defaults"] / out["n"]
    return out
