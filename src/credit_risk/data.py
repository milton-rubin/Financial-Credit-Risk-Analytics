"""Seeded synthetic data generators.

Every dataset produced here is artificial. It exists so that the library can be
run and tested end to end without using any customer or restricted information.
"""

import numpy as np
import pandas as pd
from scipy.special import expit

FEATURES = ["age", "monthly_income", "debt_to_income", "utilization",
            "months_employed", "prior_delinquencies", "housing"]


def applications(n=20_000, seed=7, drift=0.0):
    """Application-level data with a 12-month default flag.

    ``drift`` shifts the population towards higher utilisation and leverage,
    which is useful to exercise stability monitoring.
    """
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(38 - 2 * drift, 11, n), 18, 75).round()
    income = rng.lognormal(9.8 - 0.08 * drift, 0.55, n).round(-2)
    dti = np.clip(rng.beta(2.2 + drift, 5, n), 0, 1)
    utilization = np.clip(rng.beta(1.8 + 1.5 * drift, 3.2, n), 0, 1)
    employed = np.floor(rng.gamma(2.0, 30, n))
    delinquencies = rng.poisson(0.25 + 0.15 * drift, n)
    housing = rng.choice(["owner", "mortgage", "rent", "family"], n,
                         p=[0.2, 0.25, 0.35, 0.2])
    housing_effect = pd.Series(housing).map(
        {"owner": -0.35, "mortgage": -0.15, "rent": 0.25, "family": 0.05}
    ).to_numpy()
    logit = (-3.35 + 2.4 * (utilization - 0.35) + 2.0 * (dti - 0.3)
             + 0.55 * delinquencies - 0.022 * (age - 38)
             - 0.45 * (np.log(income) - 9.8) - 0.006 * (employed - 60)
             + housing_effect)
    default = rng.binomial(1, expit(logit))
    return pd.DataFrame({
        "age": age, "monthly_income": income, "debt_to_income": dti,
        "utilization": utilization, "months_employed": employed,
        "prior_delinquencies": delinquencies, "housing": housing,
        "default": default,
    })


def loan_panel(n_cohorts=24, loans_per_cohort=400, n_months=36, term=36, seed=11):
    """Monthly performance panel of amortising loans.

    Each row is one loan at one month end. Delinquency evolves as a Markov chain
    whose deterioration probability depends on borrower risk and a macro cycle.
    ``status`` is one of ``open``, ``closed`` or ``written_off``; closed and
    written-off loans appear once with that status and then leave the panel.
    Observation stops at calendar month ``n_months - 1``, so younger cohorts have
    shorter histories, as in a real portfolio.
    """
    if n_months < n_cohorts:
        raise ValueError("n_months must be at least n_cohorts")
    rng = np.random.default_rng(seed)
    cycle = 1 + 0.45 * np.sin(np.arange(n_months) / 6.0)
    rows = []
    loan_id = 0
    for cohort in range(n_cohorts):
        amounts = rng.lognormal(10.6, 0.5, loans_per_cohort).round(-2)
        risk = rng.gamma(2.0, 0.5, loans_per_cohort)
        for amount, r in zip(amounts, risk):
            loan_id += 1
            months_late = 0
            balance = amount
            for mob in range(n_months - cohort):
                month = cohort + mob
                status = "open"
                if mob > 0:
                    worsen = min(0.6, 0.014 * r * cycle[month] * (1 + 0.6 * (mob < 12)))
                    u = rng.random()
                    if months_late == 0:
                        months_late = int(u < worsen)
                        if rng.random() < 0.012 and months_late == 0:
                            status, balance = "closed", 0.0
                    elif u < 0.45:            # roll forward one bucket
                        months_late += 1
                    elif u < 0.80:            # cure
                        months_late = 0
                    if status == "open" and months_late == 0:
                        balance = max(balance - amount / term, 0.0)
                        if balance <= 0:
                            status = "closed"
                    if months_late >= 7:
                        status = "written_off"
                rows.append((loan_id, cohort, month, mob, max(months_late * 30 - 15, 0),
                             round(float(balance), 2), float(amount), status))
                if status != "open":
                    break
    return pd.DataFrame(rows, columns=[
        "loan_id", "cohort", "month", "mob", "dpd", "balance", "amount", "status"])


def recoveries(n=1_500, seed=13):
    """Defaulted exposures and their subsequent recovery cash flows."""
    rng = np.random.default_rng(seed)
    collateral = rng.choice([0, 1], n, p=[0.6, 0.4])
    ead = rng.lognormal(10.2, 0.6, n).round(2)
    cured = rng.binomial(1, 0.18 + 0.15 * collateral)
    rate = np.where(cured == 1, rng.beta(40, 2, n),
                    rng.beta(1.3 + 2.2 * collateral, 2.8, n))
    defaults = pd.DataFrame({"default_id": np.arange(n), "ead": ead,
                             "collateral": collateral, "cured": cured})
    flows = []
    for i in range(n):
        k = int(rng.integers(3, 13))
        months = np.sort(rng.choice(np.arange(1, 37), k, replace=False))
        weights = rng.dirichlet(np.ones(k))
        for m, w in zip(months, weights):
            gross = ead[i] * rate[i] * w
            cost = gross * (0.02 if cured[i] else 0.09)
            flows.append((i, int(m), round(float(gross), 2), round(float(cost), 2)))
    cash = pd.DataFrame(flows, columns=["default_id", "month", "recovery", "cost"])
    return defaults, cash


def revolving(n=3_000, seed=17):
    """Credit lines observed 12 months before default and at default."""
    rng = np.random.default_rng(seed)
    limit = rng.choice([10_000, 20_000, 40_000, 80_000], n, p=[0.35, 0.35, 0.2, 0.1])
    util = rng.beta(2, 2, n)
    drawn = (limit * util).round(2)
    ccf = np.clip(rng.beta(2, 2.5, n) + 0.25 * (0.5 - util), 0, 1)
    at_default = (drawn + ccf * (limit - drawn)).round(2)
    return pd.DataFrame({"limit": limit, "drawn_ref": drawn, "ead": at_default})
