"""One-factor Vasicek model for default rates.

A positive systematic factor ``z`` denotes an adverse economy.
"""

import numpy as np
from scipy.stats import norm

from ._checks import probability


def conditional_pd(pd_ttc, rho, z):
    """Point-in-time PD given through-the-cycle PD and the systematic factor."""
    p = probability(pd_ttc)
    r = probability(rho, "rho", allow_zero=True)
    return norm.cdf((norm.ppf(p) + np.sqrt(r) * np.asarray(z)) / np.sqrt(1 - r))


def implied_factor(default_rate, pd_ttc, rho):
    """Systematic factor consistent with an observed default rate."""
    x = probability(default_rate, "default_rate")
    p = probability(pd_ttc)
    r = probability(rho, "rho")
    return (np.sqrt(1 - r) * norm.ppf(x) - norm.ppf(p)) / np.sqrt(r)


def density(x, pd_ttc, rho):
    """Density of the default rate of an infinitely granular portfolio."""
    x = probability(x, "x")
    r = probability(rho, "rho")
    q = norm.ppf(x)
    inner = (np.sqrt(1 - r) * q - norm.ppf(probability(pd_ttc))) / np.sqrt(r)
    return np.sqrt((1 - r) / r) * np.exp(0.5 * (q**2 - inner**2))


def quantile(level, pd_ttc, rho):
    """Default rate not exceeded with probability ``level``."""
    return conditional_pd(pd_ttc, rho, norm.ppf(probability(level, "level")))


def fit(default_rates):
    """Closed-form maximum likelihood estimate of ``(pd_ttc, rho)``.

    Assumes independent periods; serial correlation or small portfolios bias the
    estimate, so treat it as indicative.
    """
    dr = probability(default_rates, "default_rates")
    if dr.ndim != 1 or dr.size < 2:
        raise ValueError("need at least two periods")
    y = norm.ppf(dr)
    var = y.var()
    if var == 0:
        raise ValueError("default rates show no variation")
    rho = var / (1 + var)
    return float(norm.cdf(y.mean() * np.sqrt(1 - rho))), float(rho)
