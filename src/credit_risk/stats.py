"""Descriptive statistics, regression diagnostics and sensitivity analysis."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera


def describe(df):
    """Numeric summary including missing share, skewness and tail percentiles."""
    num = df.select_dtypes("number")
    out = num.describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T
    out["missing_share"] = num.isna().mean()
    out["skew"] = num.skew()
    return out


def correlation(df, method="spearman"):
    return df.select_dtypes("number").corr(method=method)


def ols_report(y, x, hac_lags=None):
    """OLS with robust standard errors and the usual assumption checks.

    Uses HC1 errors, or Newey-West when ``hac_lags`` is given for time series.
    """
    design = sm.add_constant(pd.DataFrame(x).astype(float), has_constant="add")
    kwargs = ({"cov_type": "HAC", "cov_kwds": {"maxlags": hac_lags}}
              if hac_lags else {"cov_type": "HC1"})
    model = sm.OLS(np.asarray(y, dtype=float), design).fit(**kwargs)
    vif = {c: variance_inflation_factor(design.to_numpy(), i)
           for i, c in enumerate(design.columns) if c != "const"}
    resid = np.asarray(model.resid)
    diagnostics = {"breusch_pagan_p": float(het_breuschpagan(resid, design)[1]),
                   "durbin_watson": float(durbin_watson(resid)),
                   "jarque_bera_p": float(jarque_bera(resid)[1]),
                   "max_vif": float(max(vif.values())), "r_squared": float(model.rsquared)}
    return model, diagnostics


def sensitivity(func, base, shocks):
    """One-at-a-time sensitivity of ``func(**base)`` to additive shocks."""
    reference = func(**base)
    rows = []
    for name, deltas in shocks.items():
        for delta in deltas:
            value = func(**{**base, name: base[name] + delta})
            rows.append((name, delta, value, value - reference))
    return pd.DataFrame(rows, columns=["parameter", "shock", "value", "change"])


def scenarios(func, base, overrides):
    """Evaluate ``func`` under named sets of parameter values."""
    results = {"base": func(**base)}
    results.update({name: func(**{**base, **o}) for name, o in overrides.items()})
    return pd.Series(results)
