# Methodology

## Weight of Evidence and Information Value
For bin *i*: `WoE_i = ln(g_i / b_i)` and `IV = Σ (g_i − b_i) · WoE_i`, where `g` and `b` are the
smoothed shares of non-defaults and defaults. Binning is monotonic by construction. An IV above
0.5 is labelled *suspicious* because it often signals leakage.

## Scorecard
Logistic regression on WoE values. `score = offset + factor · ln((1 − PD)/PD)` with
`factor = PDO / ln 2`. Slopes are expected to be negative; `coefficients()` flags any that are not.

## Calibration
A constant added to the log-odds so the mean PD equals a chosen central tendency. It changes the
level, never the ranking. The 5.5% used in the example is an assumption, not an estimate.

## Low default portfolios
Pluto & Tasche (2005): pool each grade with all worse grades and take the largest PD still
compatible with the observed defaults at the chosen confidence. With correlation, the binomial
probability is integrated over one Gaussian factor.

## Vasicek
`PD(z) = Φ((Φ⁻¹(PD) + √ρ·z) / √(1−ρ))`, positive `z` adverse. The fit uses the moments of
`Φ⁻¹(default rate)` and assumes independent periods.

## LGD and EAD
Workout LGD: `1 − PV(recoveries − costs) / EAD`, floored at 0 and capped at 1 by default.
Incomplete workouts are not extrapolated. Two-stage model: logistic cure probability and
fractional-logit severity. CCF: `(EAD − drawn) / (limit − drawn)`, undefined without headroom.

## Basel IRB
Asymptotic single risk factor formula at 99.9%, with the supervisory correlation for each asset
class and the corporate maturity adjustment. Results are tested against published illustrative
risk weights (PD 1%, LGD 45%).

## IFRS 9
Stage 3 at 90+ DPD; stage 2 at 30+ DPD or when PD at least doubles and rises by 0.5 points.
These thresholds are illustrative parameters.

## Validation
AUC uses the Mann–Whitney statistic. The Jeffreys test evaluates the `Beta(d+½, n−d+½)` posterior
at the estimated PD. PSI thresholds (0.10 and 0.25) are market conventions, not statistical tests.

## References
- Basel Committee on Banking Supervision, *Basel Framework*, CRE31.
- Pluto, K. and Tasche, D. (2005). *Estimating probabilities of default for low default portfolios*.
- Vasicek, O. (2002). *The distribution of loan portfolio value*. Risk.
- Frye, J. and Jacobs, M. (2012). *Credit loss and systematic loss given default*.
- IFRS Foundation, *IFRS 9 Financial Instruments*, section 5.5.
- Siddiqi, N. (2006). *Credit Risk Scorecards*. Wiley.
