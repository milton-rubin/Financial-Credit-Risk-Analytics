"""Expected loss, Basel IRB risk weights and simulated portfolio loss."""

import numpy as np
from scipy.stats import norm

from ._checks import probability

ASSET_CLASSES = ("corporate", "mortgage", "qrre", "other_retail")


def expected_loss(pd_value, lgd, ead):
    return np.asarray(pd_value) * np.asarray(lgd) * np.asarray(ead)


def asset_correlation(pd_value, asset_class):
    p = probability(pd_value)
    if asset_class == "corporate":
        w = (1 - np.exp(-50 * p)) / (1 - np.exp(-50))
        return 0.12 * w + 0.24 * (1 - w)
    if asset_class == "mortgage":
        return np.full_like(p, 0.15)
    if asset_class == "qrre":
        return np.full_like(p, 0.04)
    if asset_class == "other_retail":
        w = (1 - np.exp(-35 * p)) / (1 - np.exp(-35))
        return 0.03 * w + 0.16 * (1 - w)
    raise ValueError(f"asset_class must be one of {ASSET_CLASSES}")


def irb_capital(pd_value, lgd, asset_class="corporate", maturity=2.5, pd_floor=0.0005):
    """Capital requirement K per unit of EAD at the 99.9% level.

    Educational implementation of the Basel risk-weight function for
    non-defaulted exposures. It omits firm-size and large-financial adjustments,
    output floors and jurisdiction-specific rules.
    """
    p = np.maximum(probability(pd_value, allow_zero=True), pd_floor)
    lgd = np.asarray(lgd, dtype=float)
    if (lgd < 0).any() or (lgd > 1).any():
        raise ValueError("lgd must lie in [0, 1]")
    r = asset_correlation(p, asset_class)
    stressed = norm.cdf((norm.ppf(p) + np.sqrt(r) * norm.ppf(0.999)) / np.sqrt(1 - r))
    k = lgd * (stressed - p)
    if asset_class == "corporate":
        b = (0.11852 - 0.05478 * np.log(p)) ** 2
        k = k * (1 + (np.clip(maturity, 1, 5) - 2.5) * b) / (1 - 1.5 * b)
    return k


def risk_weighted_assets(pd_value, lgd, ead, asset_class="corporate", **kwargs):
    return 12.5 * irb_capital(pd_value, lgd, asset_class, **kwargs) * np.asarray(ead, dtype=float)


def simulate_losses(pd_value, lgd, ead, rho=0.12, n_sims=20_000, seed=0, chunk=2_000):
    """Monte Carlo loss distribution under a one-factor Gaussian copula."""
    p, lgd, ead = np.broadcast_arrays(
        probability(pd_value), np.asarray(lgd, dtype=float), np.asarray(ead, dtype=float))
    probability(rho, "rho", allow_zero=True)
    rng = np.random.default_rng(seed)
    severity = np.atleast_1d(lgd * ead)
    threshold = np.atleast_1d(norm.ppf(p))
    losses = np.empty(n_sims)
    for start in range(0, n_sims, chunk):
        size = min(chunk, n_sims - start)
        z = rng.standard_normal((size, 1))
        cond = norm.cdf((threshold + np.sqrt(rho) * z) / np.sqrt(1 - rho))
        losses[start:start + size] = (rng.random(cond.shape) < cond) @ severity
    return losses


def loss_summary(losses, level=0.999):
    """Expected loss, Value at Risk, Expected Shortfall and unexpected loss."""
    x = np.asarray(losses, dtype=float)
    var = float(np.quantile(x, level))
    return {"expected_loss": float(x.mean()), "var": var,
            "expected_shortfall": float(x[x >= var].mean()),
            "unexpected_loss": var - float(x.mean())}
