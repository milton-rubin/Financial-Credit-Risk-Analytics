"""Run every module on synthetic data and write reports/results.md plus figures.

Usage:  python examples/run_end_to_end.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk import (
    binning,
    calibration,
    capital,
    data,
    ead,
    ifrs9,
    lgd,
    plotting,
    portfolio,
    scorecard,
    vasicek,
)
from credit_risk import validation as v

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "reports" / "figures"
CENTRAL_TENDENCY = 0.055


def table(df, digits=4):
    """Render a small DataFrame as a Markdown table without extra dependencies."""
    df = df.reset_index()

    def fmt(x):
        return f"{x:.{digits}f}" if isinstance(x, (float, np.floating)) else str(x)

    rows = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * df.shape[1]]
    rows += ["| " + " | ".join(fmt(x) for x in r) + " |"
             for r in df.itertuples(index=False, name=None)]
    return "\n".join(rows)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)

    # 1. PD scorecard: development, holdout and a shifted monitoring sample
    full = data.applications(30_000, seed=7)
    train, test = full.iloc[:21_000], full.iloc[21_000:]
    drifted = data.applications(9_000, seed=99, drift=0.5)
    card = scorecard.Scorecard(data.FEATURES).fit(train)
    # Illustrative long-run default rate; a real one needs a full economic cycle of data
    _, shift = calibration.calibrate_to_central_tendency(card.predict_pd(train), CENTRAL_TENDENCY)

    rows, pds = {}, {}
    for name, sample in {"train": train, "holdout": test, "drifted": drifted}.items():
        p = calibration.apply_shift(card.predict_pd(sample), shift)
        pds[name] = p
        y = sample["default"]
        rows[name] = {"observations": len(sample), "default_rate": y.mean(), "mean_pd": p.mean(),
                      "auc": v.auc(y, p), "gini": v.gini(y, p), "ks": v.ks_statistic(y, p),
                      "brier": v.brier_score(y, p),
                      "score_psi": v.psi(card.score(train), card.score(sample))}
    performance = pd.DataFrame(rows).T
    performance["observations"] = performance["observations"].astype(int)

    grades = calibration.master_scale(pds["holdout"])
    backtest = v.backtest_grades(
        calibration.grade_summary(pds["holdout"], test["default"], grades))
    roc = plotting.roc(test["default"], pds["holdout"], "Holdout ROC")
    roc.savefig(FIGURES / "roc.png", dpi=130)

    # 2. LGD and EAD
    defaults, cash = data.recoveries()
    defaults["lgd"] = lgd.workout_lgd(defaults, cash)
    defaults["log_ead"] = np.log(defaults["ead"])
    fit_part, hold_part = defaults.iloc[:1000], defaults.iloc[1000:]
    lgd_model = lgd.TwoStageLGD(["collateral", "log_ead"]).fit(fit_part)
    lgd_pred = lgd_model.predict(hold_part)
    lgd_metrics = pd.DataFrame({"value": {
        "mean_realised": hold_part["lgd"].mean(), "mean_predicted": lgd_pred.mean(),
        "mae": (lgd_pred - hold_part["lgd"]).abs().mean(),
        "somers_d": v.somers_d(hold_part["lgd"], lgd_pred)}})
    lines = data.revolving()
    ccf_table = ead.ccf_by_utilisation(lines)
    mean_ccf = float(ead.realised_ccf(lines).mean())

    # 3. Expected loss, IFRS 9 and capital on the holdout book
    rng = np.random.default_rng(1)
    limit = rng.choice([10_000, 20_000, 40_000], len(test)).astype(float)
    drawn = limit * test["utilization"].to_numpy()
    exposure = ead.exposure_at_default(limit, drawn, mean_ccf)
    lgd_value = float(lgd_pred.mean())
    pd_hold = pds["holdout"]
    el = capital.expected_loss(pd_hold, lgd_value, exposure).sum()
    rwa = capital.risk_weighted_assets(pd_hold, lgd_value, exposure, "qrre").sum()
    losses = capital.simulate_losses(pd_hold, lgd_value, exposure, rho=0.04, n_sims=20_000)
    loss = capital.loss_summary(losses)
    plotting.loss_distribution(losses, loss).savefig(FIGURES / "loss_distribution.png", dpi=130)
    cap_table = pd.DataFrame({"value": {
        "total_ead": exposure.sum(), "expected_loss": el, "irb_rwa_qrre": rwa,
        "simulated_var_999": loss["var"], "simulated_es_999": loss["expected_shortfall"]}})
    scenarios = {"baseline": (0.6, 0.0), "upside": (0.15, -1.0), "downside": (0.25, 1.5)}
    ecl_table = ifrs9.scenario_weighted_ecl(2, 0.05, lgd_value, [10_000, 7_000, 3_500], scenarios)

    # 4. Through-the-cycle parameters from a simulated default-rate history
    z = np.random.default_rng(5).standard_normal(60)
    history = vasicek.conditional_pd(0.04, 0.08, z)
    pd_ttc, rho = vasicek.fit(history)

    # 5. Portfolio monitoring
    panel = data.loan_panel()
    kpis = portfolio.delinquency_kpis(panel)
    matrix = portfolio.transitions(panel)
    curves = portfolio.vintage_curves(panel)
    rolls = portfolio.roll_rates(panel, weight="balance").mean().to_frame("average_roll_rate")
    plotting.delinquency(kpis).savefig(FIGURES / "delinquency.png", dpi=130)
    plotting.heatmap(matrix).savefig(FIGURES / "transition_matrix.png", dpi=130)
    plotting.vintages(curves).savefig(FIGURES / "vintages.png", dpi=130)

    iv = binning.information_value_report(train, data.FEATURES, "default").set_index("feature")
    sections = [
        "# Results on synthetic data",
        ("Generated by `examples/run_end_to_end.py`. **All data are simulated**, so these "
        "figures demonstrate that the code works; they say nothing about any real portfolio "
        "and no model here is validated for use."),
        "## Information Value", table(iv),
        "## Scorecard coefficients", table(card.coefficients()),
        "## Discrimination and stability", table(performance),
        "## Holdout backtest by grade", table(backtest),
        "## LGD (out of sample)", table(lgd_metrics),
        "## CCF by utilisation", table(ccf_table),
        "## Expected loss and capital", table(cap_table, 0),
        "## IFRS 9 scenario-weighted ECL (one stage 2 exposure)",
        table(ecl_table.set_index("scenario")),
        "## Vasicek fit",
        f"True PD 4.00%, rho 0.080 → estimated PD {pd_ttc:.2%}, rho {rho:.3f} (60 periods).",
        "## Average balance roll rates", table(rolls),
    ]
    (ROOT / "reports" / "results.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    print("\n\n".join(sections[2:]))


if __name__ == "__main__":
    main()
