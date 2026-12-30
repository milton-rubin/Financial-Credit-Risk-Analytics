"""Shared input validation."""

import numpy as np


def binary_and_score(y_true, score):
    """Return clean 1-D arrays for a binary target and a numeric score."""
    y = np.asarray(y_true)
    s = np.asarray(score, dtype=float)
    if y.ndim != 1 or s.ndim != 1 or y.size != s.size:
        raise ValueError("target and score must be 1-D arrays of equal length")
    if y.size == 0:
        raise ValueError("empty input")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("target must contain only 0 and 1")
    if not np.isfinite(s).all():
        raise ValueError("score contains missing or infinite values")
    y = y.astype(int)
    if y.min() == y.max():
        raise ValueError("target needs both classes")
    return y, s


def probability(value, name="pd", allow_zero=False):
    """Validate probabilities (scalar or array) and return them as floats."""
    p = np.asarray(value, dtype=float)
    low_ok = (p >= 0) if allow_zero else (p > 0)
    if not (np.isfinite(p).all() and low_ok.all() and (p < 1).all()):
        bounds = "[0, 1)" if allow_zero else "(0, 1)"
        raise ValueError(f"{name} must lie in {bounds}")
    return p


def require_columns(df, columns):
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise KeyError(f"missing columns: {missing}")
