"""Weight of Evidence binning and Information Value.

Convention: ``WoE = ln(share of non-defaults / share of defaults)``, so a higher
WoE means lower risk.
"""

import itertools

import numpy as np
import pandas as pd

from ._checks import binary_and_score


class WoEBinner:
    """Supervised binning of one risk factor.

    Numeric variables start from quantile bins. Adjacent bins are then merged
    until every bin holds at least ``min_share`` of observations, contains both
    classes, and the default rate is monotonic. Categorical variables keep one
    bin per level. Missing values get their own bin.
    """

    MISSING = "Missing"

    def __init__(self, max_bins=10, min_share=0.05, smoothing=0.5):
        if max_bins < 2 or not 0 < min_share < 0.5:
            raise ValueError("need max_bins >= 2 and 0 < min_share < 0.5")
        self.max_bins = max_bins
        self.min_share = min_share
        self.smoothing = smoothing

    def fit(self, x, y):
        x = pd.Series(x).reset_index(drop=True)
        y, _ = binary_and_score(y, np.zeros(len(x)))
        self.numeric_ = pd.api.types.is_numeric_dtype(x)
        if self.numeric_:
            self.edges_ = self._numeric_edges(x, y)
        labels = self._assign(x)
        table = pd.DataFrame({"bin": labels, "bad": y}).groupby("bin", sort=False)["bad"]
        table = table.agg(n="size", bads="sum")
        table["goods"] = table["n"] - table["bads"]
        k = len(table)
        dist_good = (table["goods"] + self.smoothing) / (table["goods"].sum() + k * self.smoothing)
        dist_bad = (table["bads"] + self.smoothing) / (table["bads"].sum() + k * self.smoothing)
        table["default_rate"] = table["bads"] / table["n"]
        table["woe"] = np.log(dist_good / dist_bad)
        table["iv"] = (dist_good - dist_bad) * table["woe"]
        if self.numeric_:
            order = [b for b in self._numeric_labels() if b in table.index]
            order += [b for b in table.index if b == self.MISSING]
            table = table.loc[order]
        else:
            table = table.sort_values("woe")
        self.table_ = table
        self.iv_ = float(table["iv"].sum())
        return self

    def transform(self, x):
        """Map values to WoE. Unseen categories receive 0 (neutral evidence)."""
        x = pd.Series(x)
        woe = self._assign(x.reset_index(drop=True)).map(self.table_["woe"].to_dict())
        return pd.Series(woe.astype(float).fillna(0.0).to_numpy(), index=x.index)

    def _numeric_edges(self, x, y):
        valid = x.notna().to_numpy()
        values, target = x.to_numpy(dtype=float)[valid], y[valid]
        cuts = np.unique(np.quantile(values, np.linspace(0, 1, self.max_bins + 1))[1:-1])
        cuts = list(cuts[cuts < values.max()])
        direction = np.sign(np.corrcoef(values, target)[0, 1]) or 1.0
        while cuts:
            idx = np.searchsorted(cuts, values, side="left")
            n = np.bincount(idx, minlength=len(cuts) + 1)
            bad = np.bincount(idx, weights=target, minlength=len(cuts) + 1)
            rate = np.divide(bad, n, out=np.zeros_like(bad), where=n > 0)
            weak = np.where((n < self.min_share * len(values)) | (bad == 0) | (bad == n))[0]
            if weak.size:
                i = int(weak[0])
                del cuts[min(i, len(cuts) - 1)]
                continue
            breaks = np.where(direction * np.diff(rate) < 0)[0]
            if not breaks.size:
                break
            del cuts[int(breaks[0])]
        return np.array(cuts, dtype=float)

    def _numeric_labels(self):
        bounds = [-np.inf, *self.edges_, np.inf]
        return [f"({lo:.4g}, {hi:.4g}]" for lo, hi in itertools.pairwise(bounds)]

    def _assign(self, x):
        missing = x.isna().to_numpy()
        if self.numeric_:
            labels = np.array(self._numeric_labels(), dtype=object)
            idx = np.searchsorted(self.edges_, x.fillna(0).to_numpy(dtype=float), side="left")
            out = labels[idx]
        else:
            out = x.astype(str).to_numpy(dtype=object)
        out = np.where(missing, self.MISSING, out)
        return pd.Series(out, dtype=object)


def information_value_report(df, features, target, **kwargs):
    """Rank candidate risk factors by Information Value."""
    rows = [(f, WoEBinner(**kwargs).fit(df[f], df[target]).iv_) for f in features]
    out = pd.DataFrame(rows, columns=["feature", "iv"]).sort_values("iv", ascending=False)
    out["strength"] = pd.cut(out["iv"], [-np.inf, 0.02, 0.1, 0.3, 0.5, np.inf],
                             labels=["not predictive", "weak", "medium", "strong", "suspicious"])
    return out.reset_index(drop=True)
