# Financial & Credit Risk Analytics

![tests](https://github.com/milton-rubin/Financial-Credit-Risk-Analytics/actions/workflows/tests.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-1f3a5f)
![License](https://img.shields.io/badge/License-MIT-2a9d8f)

> **Resumen (ES).** Librería en Python para modelar riesgo de crédito y monitorear carteras:
> PD, LGD, EAD, pérdida esperada, IFRS 9, capital IRB, análisis de cosechas y roll rates, y
> validación de modelos. Todos los ejemplos usan **datos sintéticos**.

## What is inside

| Area | Module | Contents |
|---|---|---|
| PD and scoring | `binning`, `scorecard`, `calibration` | WoE/IV monotonic binning, logistic scorecard, PDO scaling, intercept calibration, rating scale |
| Low default portfolios | `low_default` | Pluto–Tasche upper bounds, with and without asset correlation |
| Default-rate modelling | `vasicek` | PIT/TTC conversion, implied factor, density, quantiles, maximum likelihood fit |
| LGD and EAD | `lgd`, `ead` | Workout LGD, two-stage cure/severity model, Frye–Jacobs downturn, CCF |
| Loss and capital | `capital`, `ifrs9` | Expected loss, Basel IRB risk weights, Monte Carlo VaR/ES, staging and scenario ECL |
| Portfolio monitoring | `portfolio` | Over 30/60/90, NPL and coverage, roll rates, transition matrices, vintages, pool factor, HHI |
| Scenario analysis | `stress` | Segment-level EAD, PD and LGD shocks; stressed expected loss and incremental loss |
| Validation | `validation` | ROC, AUC, Gini, KS, precision/recall, PSI/CSI, Brier, Hosmer–Lemeshow, binomial and Jeffreys tests, Somers' D |
| Statistics | `stats` | Descriptives, correlation, robust OLS with diagnostics, sensitivity and scenarios |
| Loan mathematics | `loans` | Repayment schedules and effective annual rate |

```mermaid
flowchart LR
  D[Data] --> B[WoE binning] --> S[Scorecard] --> C[Calibration] --> PD
  D --> LGD
  D --> EAD
  PD --> EL[EL, IFRS 9, IRB capital]
  LGD --> EL
  EAD --> EL
  PD --> V[Validation and backtesting]
  D --> M[Portfolio monitoring]
```

## Quick start

```bash
git clone https://github.com/milton-rubin/Financial-Credit-Risk-Analytics.git
cd Financial-Credit-Risk-Analytics
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
python examples/run_end_to_end.py
python examples/run_stress_test.py
```

```python
from credit_risk import data, scorecard, validation

df = data.applications(20_000)
card = scorecard.Scorecard(data.FEATURES).fit(df.iloc[:14_000])
holdout = df.iloc[14_000:]
pd_hat = card.predict_pd(holdout)
print(validation.gini(holdout["default"], pd_hat))
```

## Portfolio stress testing

The additional `credit_risk.stress` module applies explicit scenario assumptions to segment-level
exposures. It reports stressed EAD, PD, LGD, expected loss and incremental loss, including a
portfolio total. The example in `examples/run_stress_test.py` uses synthetic segment exposures.

```python
import pandas as pd
from credit_risk.stress import stress_portfolio

exposures = pd.DataFrame({
    "segment": ["retail", "SME"], "ead": [1_000_000, 500_000],
    "pd": [0.02, 0.04], "lgd": [0.35, 0.45],
})
scenarios = pd.DataFrame({
    "scenario": ["adverse"], "pd_multiplier": [1.5],
    "lgd_addon": [0.10], "ead_multiplier": [1.02],
})
result = stress_portfolio(exposures, scenarios)
```

The shocks are user-specified sensitivities, not estimated macroeconomic elasticities. The module
is a one-period calculation and does not model default correlation, lifetime PD term structures,
discounting or management actions.

## Demonstration output

Produced by the example script on simulated data. Full tables are in
[`reports/results.md`](reports/results.md).

| Sample | AUC | Gini | KS | Score PSI vs train |
|---|---|---|---|---|
| Train | 0.720 | 0.440 | 0.334 | 0.000 |
| Holdout | 0.678 | 0.356 | 0.271 | 0.001 |
| Deliberately shifted | 0.717 | 0.434 | 0.325 | 0.163 |

**How to read it.** The holdout Gini is about eight points below the training value, a gap worth
investigating before any real use. The shifted sample keeps its ranking power but its score
distribution moves (PSI between 0.10 and 0.25), which would call for monitoring even though AUC
alone would not show a problem.

| Transition matrix | Vintage curves |
|---|---|
| ![transition matrix](reports/figures/transition_matrix.png) | ![vintages](reports/figures/vintages.png) |

## Limitations

- Data are synthetic. **No model here is validated** for credit decisions, provisions or capital.
- IFRS 9 staging and ECL are simplified: constant hazard, no prepayment, scenario shifts that do
  not revert to the mean.
- The IRB function omits firm-size and large-financial adjustments, output floors and local rules.
  It is not an implementation of CNBV requirements.
- Calibration tests are one-sided (they flag underestimation) and assume independent defaults.
- Roll rates compare consecutive month ends; intra-month cures are not observed.

Assumptions and formulas: [`docs/methodology.md`](docs/methodology.md).

## Author

Milton Rubin Sánchez · Economist (El Colegio de México)
