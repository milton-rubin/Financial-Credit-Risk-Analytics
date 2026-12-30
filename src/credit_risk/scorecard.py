"""Logistic regression scorecard on WoE-encoded risk factors."""

import numpy as np
import pandas as pd
import statsmodels.api as sm

from ._checks import require_columns
from .binning import WoEBinner


class Scorecard:
    """WoE + logistic regression with points-to-double-odds scaling.

    The score rises as risk falls: ``score = offset + factor * ln(good/bad odds)``.
    """

    def __init__(self, features, base_score=600, base_odds=50, pdo=20, min_iv=0.02, **binning):
        if not features:
            raise ValueError("at least one feature is required")
        if pdo <= 0 or base_odds <= 0:
            raise ValueError("pdo and base_odds must be positive")
        self.features = list(features)
        self.base_score, self.base_odds, self.pdo = base_score, base_odds, pdo
        self.min_iv = min_iv
        self.binning = binning

    def fit(self, df, target="default"):
        require_columns(df, [*self.features, target])
        y = df[target].to_numpy()
        binners = {f: WoEBinner(**self.binning).fit(df[f], y) for f in self.features}
        self.selected_ = [f for f, b in binners.items() if b.iv_ >= self.min_iv]
        if not self.selected_:
            raise ValueError("no feature reaches the minimum Information Value")
        self.binners_ = {f: binners[f] for f in self.selected_}
        self.iv_ = pd.Series({f: b.iv_ for f, b in binners.items()}).sort_values(ascending=False)
        self.model_ = sm.Logit(y, self._design(df)).fit(disp=False)
        return self

    def _design(self, df):
        woe = pd.DataFrame({f: self.binners_[f].transform(df[f]) for f in self.selected_})
        return sm.add_constant(woe, has_constant="add")

    def predict_pd(self, df):
        require_columns(df, self.selected_)
        return np.asarray(self.model_.predict(self._design(df)))

    def score(self, df):
        factor = self.pdo / np.log(2)
        offset = self.base_score - factor * np.log(self.base_odds)
        p = np.clip(self.predict_pd(df), 1e-12, 1 - 1e-12)
        return offset + factor * np.log((1 - p) / p)

    def coefficients(self):
        """Estimates with significance. With this WoE convention slopes should be negative."""
        m = self.model_
        out = pd.DataFrame({"estimate": m.params, "std_error": m.bse,
                            "z": m.tvalues, "p_value": m.pvalues})
        out["sign_ok"] = (out["estimate"] < 0) | (out.index == "const")
        return out

    def points_table(self):
        """Points awarded per attribute; a row's points add up to the total score."""
        factor = self.pdo / np.log(2)
        offset = self.base_score - factor * np.log(self.base_odds)
        k = len(self.selected_)
        const = self.model_.params["const"]
        frames = []
        for f in self.selected_:
            t = self.binners_[f].table_
            beta = self.model_.params[f]
            points = offset / k - factor * (beta * t["woe"] + const / k)
            frames.append(pd.DataFrame({"feature": f, "bin": t.index, "n": t["n"],
                                        "default_rate": t["default_rate"],
                                        "woe": t["woe"], "points": points}))
        return pd.concat(frames, ignore_index=True)
