import pandas as pd
import pytest

from credit_risk.stress import stress_portfolio


def test_stress_portfolio_applies_shocks_and_reports_totals():
    exposures = pd.DataFrame({
        "segment": ["retail", "sme"],
        "ead": [1_000_000, 500_000],
        "pd": [0.02, 0.04],
        "lgd": [0.35, 0.45],
    })
    scenarios = pd.DataFrame({
        "scenario": ["baseline", "adverse"],
        "pd_multiplier": [1.0, 1.5],
        "lgd_addon": [0.0, 0.10],
        "ead_multiplier": [1.0, 1.02],
    })
    result = stress_portfolio(exposures, scenarios)
    adverse_total = result.query("scenario == 'adverse' and segment == 'TOTAL'").iloc[0]
    assert adverse_total.expected_loss > adverse_total.base_expected_loss
    assert adverse_total.incremental_loss == pytest.approx(
        adverse_total.expected_loss - adverse_total.base_expected_loss
    )
    assert len(result) == 6


def test_stress_caps_pd_and_lgd_at_one():
    e = pd.DataFrame({"segment": ["x"], "ead": [100], "pd": [0.8], "lgd": [0.9]})
    s = pd.DataFrame({"scenario": ["tail"], "pd_multiplier": [3], "lgd_addon": [0.5], "ead_multiplier": [1]})
    row = stress_portfolio(e, s).query("segment == 'x'").iloc[0]
    assert row.pd_stressed == 1
    assert row.lgd_stressed == 1


def test_stress_rejects_invalid_probabilities():
    e = pd.DataFrame({"segment": ["x"], "ead": [100], "pd": [1.2], "lgd": [0.4]})
    s = pd.DataFrame({"scenario": ["base"], "pd_multiplier": [1], "lgd_addon": [0], "ead_multiplier": [1]})
    with pytest.raises(ValueError, match="pd"):
        stress_portfolio(e, s)
