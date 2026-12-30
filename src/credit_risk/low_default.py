"""Conservative PD estimates for low default portfolios (Pluto & Tasche, 2005)."""

import numpy as np
from scipy.optimize import brentq
from scipy.stats import beta, binom

from .vasicek import conditional_pd

_NODES, _WEIGHTS = np.polynomial.hermite_e.hermegauss(120)
_WEIGHTS = _WEIGHTS / _WEIGHTS.sum()


def upper_bound_pd(defaults, n, confidence=0.9, rho=0.0):
    """Upper confidence bound for the PD.

    With ``rho = 0`` defaults are independent and the bound is a Beta quantile.
    Otherwise defaults share one systematic factor, integrated by quadrature.
    """
    if n <= 0 or not 0 <= defaults < n:
        raise ValueError("need n > 0 and 0 <= defaults < n")
    if not 0 < confidence < 1 or not 0 <= rho < 1:
        raise ValueError("need 0 < confidence < 1 and 0 <= rho < 1")
    if rho == 0:
        return float(beta.ppf(confidence, defaults + 1, n - defaults))

    def excess(p):
        cdf = binom.cdf(defaults, n, conditional_pd(p, rho, _NODES))
        return float(np.dot(_WEIGHTS, cdf)) - (1 - confidence)

    return float(brentq(excess, 1e-10, 1 - 1e-10))


def pluto_tasche(obligors, defaults, confidence=0.9, rho=0.0):
    """Grade PDs from best to worst, pooling each grade with all worse grades."""
    n = np.asarray(obligors, dtype=int)
    d = np.asarray(defaults, dtype=int)
    if n.shape != d.shape or n.ndim != 1 or (d < 0).any() or (d > n).any():
        raise ValueError("obligors and defaults must be aligned, with 0 <= d <= n")
    pooled_n = n[::-1].cumsum()[::-1]
    pooled_d = d[::-1].cumsum()[::-1]
    return np.array([upper_bound_pd(int(di), int(ni), confidence, rho)
                     for ni, di in zip(pooled_n, pooled_d)])
