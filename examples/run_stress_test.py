"""Illustrative one-period portfolio stress test using synthetic exposures."""
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from credit_risk.stress import stress_portfolio  # noqa: E402

exposures = pd.DataFrame({
    "segment": ["Payroll", "Credit card", "SME", "Auto"],
    "ead": [85_000_000, 42_000_000, 68_000_000, 35_000_000],
    "pd": [0.018, 0.052, 0.041, 0.027],
    "lgd": [0.32, 0.78, 0.46, 0.39],
})
scenarios = pd.DataFrame({
    "scenario": ["Baseline", "Moderate", "Severe"],
    "pd_multiplier": [1.0, 1.35, 1.85],
    "lgd_addon": [0.0, 0.06, 0.14],
    "ead_multiplier": [1.0, 1.01, 1.03],
})
result = stress_portfolio(exposures, scenarios)
print(result.to_string(index=False, formatters={
    "ead_stressed": "{:,.0f}".format,
    "base_expected_loss": "{:,.0f}".format,
    "expected_loss": "{:,.0f}".format,
    "incremental_loss": "{:,.0f}".format,
}))
Path("reports").mkdir(exist_ok=True)
result.to_csv("reports/stress_test_results.csv", index=False)
print("\nSaved reports/stress_test_results.csv (synthetic illustration).")
