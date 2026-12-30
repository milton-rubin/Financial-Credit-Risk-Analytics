"""Simplified IFRS 9 staging and Expected Credit Loss.

This illustrates the mechanics. It is not an accounting policy.
"""

import numpy as np
import pandas as pd

from .vasicek import conditional_pd


def stage(dpd, pd_current, pd_origination, relative=2.0, absolute=0.005):
    """Stage 3: 90+ DPD. Stage 2: 30+ DPD or significant PD increase."""
    dpd, now, then = (np.asarray(v, dtype=float) for v in (dpd, pd_current, pd_origination))
    sicr = (now >= relative * then) & (now - then >= absolute)
    return np.where(dpd >= 90, 3, np.where((dpd >= 30) | sicr, 2, 1))


def marginal_pd(annual_pd, years):
    """Unconditional default probability in each year under a constant hazard."""
    if years < 1 or not 0 <= annual_pd <= 1:
        raise ValueError("need years >= 1 and 0 <= annual_pd <= 1")
    survival = (1 - annual_pd) ** np.arange(years + 1)
    return survival[:-1] - survival[1:]


def ecl(stage_value, annual_pd, lgd, exposure_path, rate=0.1):
    """ECL of one exposure; ``exposure_path`` holds the expected EAD per year.

    Stage 1 covers the first year, stage 2 the remaining lifetime and stage 3
    applies a default probability of one to the current exposure.
    """
    path = np.asarray(exposure_path, dtype=float)
    if path.ndim != 1 or path.size == 0 or stage_value not in (1, 2, 3):
        raise ValueError("need a 1-D exposure path and stage in {1, 2, 3}")
    if stage_value == 3:
        return float(lgd * path[0])
    horizon = 1 if stage_value == 1 else path.size
    discount = (1 + rate) ** -np.arange(1, horizon + 1)
    return float(np.sum(marginal_pd(annual_pd, horizon) * lgd * path[:horizon] * discount))


def scenario_weighted_ecl(stage_value, pd_ttc, lgd, exposure_path, scenarios, rho=0.12, rate=0.1):
    """Probability-weighted ECL over macro scenarios ``{name: (weight, z)}``.

    A simplification: each scenario shifts PD through the Vasicek factor and
    keeps it flat over the whole horizon (no mean reversion).
    """
    if not np.isclose(sum(w for w, _ in scenarios.values()), 1.0):
        raise ValueError("scenario weights must add to one")
    rows = []
    for name, (weight, z) in scenarios.items():
        p = float(conditional_pd(pd_ttc, rho, z))
        value = ecl(stage_value, p, lgd, exposure_path, rate)
        rows.append((name, weight, p, value, weight * value))
    return pd.DataFrame(rows, columns=["scenario", "weight", "pd", "ecl", "weighted_ecl"])
