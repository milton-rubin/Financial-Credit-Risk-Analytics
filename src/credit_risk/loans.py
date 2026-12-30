"""Loan repayment schedules and effective interest rate."""

import numpy as np
import pandas as pd
from scipy.optimize import brentq


def amortisation_schedule(principal, annual_rate, months, method="annuity"):
    """Monthly schedule for ``annuity``, ``linear`` or ``bullet`` repayment."""
    if principal <= 0 or months < 1 or annual_rate < 0:
        raise ValueError("need principal > 0, months >= 1 and annual_rate >= 0")
    r = annual_rate / 12
    if method == "annuity":
        payment = principal / months if r == 0 else principal * r / (1 - (1 + r) ** -months)
    elif method not in ("linear", "bullet"):
        raise ValueError("method must be annuity, linear or bullet")
    balance = principal
    rows = []
    for m in range(1, months + 1):
        interest = balance * r
        if method == "annuity":
            amort = payment - interest
        elif method == "linear":
            amort = principal / months
        else:
            amort = principal if m == months else 0.0
        amort = balance if m == months else amort
        rows.append((m, balance, interest, amort, interest + amort, balance - amort))
        balance -= amort
    return pd.DataFrame(rows, columns=["month", "opening", "interest", "principal",
                                       "payment", "closing"])


def effective_annual_rate(principal, payments, upfront_fee=0.0):
    """Annualised internal rate of return of monthly payments net of fees."""
    cash = np.asarray(payments, dtype=float)
    net = principal - upfront_fee
    if net <= 0 or (cash < 0).any() or cash.sum() <= 0:
        raise ValueError("need a positive disbursement and non-negative payments")
    t = np.arange(1, cash.size + 1)

    def npv(r):
        return float(np.sum(cash * (1 + r) ** -t)) - net

    monthly = brentq(npv, -0.5, 10.0)
    return float((1 + monthly) ** 12 - 1)
