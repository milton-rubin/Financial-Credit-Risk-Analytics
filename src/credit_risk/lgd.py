"""Loss Given Default: workout LGD, models and downturn adjustment."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

from ._checks import probability, require_columns


def workout_lgd(defaults, cash_flows, annual_rate=0.10, floor=0.0, cap=1.0):
    """Realised LGD: one minus discounted net recoveries over EAD.

    Only closed workouts should be supplied; incomplete recoveries bias LGD up.
    """
    require_columns(defaults, ["default_id", "ead"])
    require_columns(cash_flows, ["default_id", "month", "recovery", "cost"])
    if (defaults["ead"] <= 0).any():
        raise ValueError("ead must be positive")
    if annual_rate <= -1:
        raise ValueError("annual_rate must exceed -1")
    discount = (1 + annual_rate) ** (-cash_flows["month"] / 12)
    pv = ((cash_flows["recovery"] - cash_flows["cost"]) * discount)
    pv = pv.groupby(cash_flows["default_id"]).sum()
    recovered = defaults["default_id"].map(pv).fillna(0.0)
    return (1 - recovered / defaults["ead"]).clip(floor, cap)


class TwoStageLGD:
    """LGD = P(cure) x LGD(cured) + (1 - P(cure)) x LGD(not cured).

    The cure probability is a logistic regression; the severity of non-cures is
    a fractional logit, which keeps predictions inside (0, 1).
    """

    def __init__(self, features):
        self.features = list(features)

    def fit(self, df, lgd_col="lgd", cure_col="cured"):
        require_columns(df, [*self.features, lgd_col, cure_col])
        x = sm.add_constant(df[self.features].astype(float), has_constant="add")
        cured = df[cure_col] == 1
        if cured.all() or not cured.any():
            raise ValueError("need both cured and non-cured defaults")
        self.cure_model_ = sm.Logit(df[cure_col], x).fit(disp=False)
        self.severity_model_ = sm.GLM(
            df.loc[~cured, lgd_col].clip(0, 1), x[~cured],
            family=sm.families.Binomial()).fit(cov_type="HC1")
        self.cured_lgd_ = float(df.loc[cured, lgd_col].mean())
        return self

    def predict(self, df):
        x = sm.add_constant(df[self.features].astype(float), has_constant="add")
        p = np.asarray(self.cure_model_.predict(x))
        severity = np.asarray(self.severity_model_.predict(x))
        return pd.Series(p * self.cured_lgd_ + (1 - p) * severity, index=df.index)


def downturn_lgd(lgd_long_run, pd_long_run, stressed_pd, rho):
    """Frye-Jacobs LGD consistent with a stressed default rate."""
    lgd = probability(lgd_long_run, "lgd_long_run")
    p = probability(pd_long_run)
    s = probability(stressed_pd, "stressed_pd")
    r = probability(rho, "rho", allow_zero=True)
    k = (norm.ppf(p) - norm.ppf(p * lgd)) / np.sqrt(1 - r)
    return norm.cdf(norm.ppf(s) - k) / s
