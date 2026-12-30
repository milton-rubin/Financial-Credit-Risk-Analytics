import numpy as np
import pandas as pd
import pytest

from credit_risk import data
from credit_risk import portfolio as pf


@pytest.fixture
def tiny():
    """Loan 1 rolls current -> 30 DPD; loan 2 stays current then closes."""
    return pd.DataFrame(
        [(1, 0, 0, 0, 0, 100.0, 100.0, "open"), (1, 0, 1, 1, 30, 100.0, 100.0, "open"),
         (2, 0, 0, 0, 0, 300.0, 300.0, "open"), (2, 0, 1, 1, 0, 200.0, 300.0, "open"),
         (2, 0, 2, 2, 0, 0.0, 300.0, "closed")],
        columns=["loan_id", "cohort", "month", "mob", "dpd", "balance", "amount", "status"])


def test_bucket_boundaries():
    assert list(pf.bucket([0, 1, 29, 30, 59, 60, 89, 90])) == [
        "current", "1-29", "1-29", "30-59", "30-59", "60-89", "60-89", "90+"]


def test_kpis_are_balance_weighted(tiny):
    k = pf.delinquency_kpis(tiny)
    assert k.loc[1, "over30"] == pytest.approx(100 / 300)
    assert k.loc[1, "over90"] == 0


def test_transition_matrix_counts_and_balances(tiny):
    first = tiny[tiny.month <= 1]
    assert pf.transitions(first).loc["current", "30-59"] == pytest.approx(0.5)
    assert pf.transitions(first, weight="balance").loc["current", "30-59"] == pytest.approx(0.25)


def test_exit_within_horizon_is_counted(tiny):
    m = pf.transitions(tiny, horizon=2)
    assert m.loc["current", "closed"] == pytest.approx(1.0)


def test_synthetic_panel_invariants():
    panel = data.loan_panel(n_cohorts=8, loans_per_cohort=150, n_months=16)
    matrix = pf.transitions(panel)
    assert np.allclose(matrix.dropna().sum(axis=1), 1)
    curves = pf.vintage_curves(panel)
    assert (curves.diff(axis=1).fillna(0) >= 0).all().all()
    assert pf.cohort_pool_factor(panel)[0].eq(1).all()
    rates = pf.roll_rates(panel).stack().dropna()
    assert rates.between(0, 1).all() and rates.max() > 0


def test_concentration():
    c = pf.concentration([25, 25, 25, 25], top=2)
    assert c["hhi"] == pytest.approx(0.25) and c["top_share"] == pytest.approx(0.5)
