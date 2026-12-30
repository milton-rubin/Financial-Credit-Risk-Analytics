"""Scenario-based credit portfolio stress testing.

The engine applies transparent shocks to segment-level EAD, PD and LGD. It is a
sensitivity framework, not a macroeconomic satellite model: users must estimate
or explicitly justify the scenario multipliers and LGD add-ons they supply.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_REQUIRED_EXPOSURE = {"segment", "ead", "pd", "lgd"}
_REQUIRED_SCENARIO = {"scenario", "pd_multiplier", "lgd_addon", "ead_multiplier"}


def _check_probability(values: pd.Series, name: str) -> None:
    if values.isna().any() or (~values.between(0, 1)).any():
        raise ValueError(f"{name} must contain finite probabilities between 0 and 1")


def stress_portfolio(exposures: pd.DataFrame, scenarios: pd.DataFrame) -> pd.DataFrame:
    """Calculate segment and total expected losses under user-defined scenarios.

    Parameters
    ----------
    exposures:
        One row per segment (or exposure) with ``segment``, ``ead``, ``pd`` and
        ``lgd``. PD and LGD are decimal probabilities, not percentages.
    scenarios:
        One row per scenario with ``scenario``, ``pd_multiplier``,
        ``lgd_addon`` and ``ead_multiplier``. Multipliers must be non-negative;
        LGD add-ons are absolute decimal increments and are capped at 100%.

    Returns
    -------
    pandas.DataFrame
        Segment-level scenario EAD, PD, LGD, expected loss and incremental loss.
        A ``TOTAL`` row is appended for each scenario.

    Notes
    -----
    Expected loss is ``EAD_scenario * PD_scenario * LGD_scenario``. This static
    one-period calculation does not model default correlation, migration,
    discounting, lifetime PD term structures or management actions.
    """
    missing_e = _REQUIRED_EXPOSURE.difference(exposures.columns)
    missing_s = _REQUIRED_SCENARIO.difference(scenarios.columns)
    if missing_e:
        raise ValueError(f"exposures missing columns: {sorted(missing_e)}")
    if missing_s:
        raise ValueError(f"scenarios missing columns: {sorted(missing_s)}")
    if exposures.empty or scenarios.empty:
        raise ValueError("exposures and scenarios must not be empty")

    e = exposures[list(_REQUIRED_EXPOSURE)].copy()
    s = scenarios[list(_REQUIRED_SCENARIO)].copy()
    for col in ("ead", "pd", "lgd"):
        e[col] = pd.to_numeric(e[col], errors="raise")
        if not np.isfinite(e[col]).all():
            raise ValueError(f"{col} must be finite")
    if (e["ead"] < 0).any():
        raise ValueError("ead must be non-negative")
    _check_probability(e["pd"], "pd")
    _check_probability(e["lgd"], "lgd")
    for col in ("pd_multiplier", "ead_multiplier", "lgd_addon"):
        s[col] = pd.to_numeric(s[col], errors="raise")
        if not np.isfinite(s[col]).all() or (s[col] < 0).any():
            raise ValueError(f"{col} must be finite and non-negative")
    if s["scenario"].duplicated().any():
        raise ValueError("scenario names must be unique")

    base = e.assign(
        base_expected_loss=e["ead"] * e["pd"] * e["lgd"],
    )
    outputs = []
    for row in s.itertuples(index=False):
        stressed = base.copy()
        stressed["scenario"] = row.scenario
        stressed["ead_stressed"] = stressed["ead"] * row.ead_multiplier
        stressed["pd_stressed"] = (stressed["pd"] * row.pd_multiplier).clip(upper=1.0)
        stressed["lgd_stressed"] = (stressed["lgd"] + row.lgd_addon).clip(upper=1.0)
        stressed["expected_loss"] = (
            stressed["ead_stressed"] * stressed["pd_stressed"] * stressed["lgd_stressed"]
        )
        stressed["incremental_loss"] = stressed["expected_loss"] - stressed["base_expected_loss"]
        outputs.append(stressed[[
            "scenario", "segment", "ead_stressed", "pd_stressed", "lgd_stressed",
            "base_expected_loss", "expected_loss", "incremental_loss",
        ]])
        total = stressed[["base_expected_loss", "expected_loss", "incremental_loss"]].sum()
        outputs.append(pd.DataFrame([{
            "scenario": row.scenario,
            "segment": "TOTAL",
            "ead_stressed": stressed["ead_stressed"].sum(),
            "pd_stressed": np.nan,
            "lgd_stressed": np.nan,
            **total.to_dict(),
        }]))
    return pd.concat(outputs, ignore_index=True)
