import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad

from credit_risk import (
    binning,
    calibration,
    capital,
    data,
    ead,
    ifrs9,
    lgd,
    loans,
    low_default,
    scorecard,
    vasicek,
)


@pytest.fixture(scope="module")
def apps():
    return data.applications(8000)


def test_woe_bins_are_monotonic_and_handle_missing(apps):
    x = apps["utilization"].copy()
    x.iloc[:200] = np.nan
    b = binning.WoEBinner().fit(x, apps["default"])
    rates = b.table_.drop("Missing")["default_rate"].to_numpy()
    assert (np.diff(rates) >= 0).all()
    assert "Missing" in b.table_.index
    assert b.transform(x).notna().all()


def test_unseen_category_is_neutral(apps):
    b = binning.WoEBinner().fit(apps["housing"], apps["default"])
    assert b.transform(pd.Series(["boat"])).iloc[0] == 0


def test_scorecard_points_add_up_to_score(apps):
    card = scorecard.Scorecard(data.FEATURES).fit(apps)
    points = card.points_table()
    row = apps.iloc[[5]]
    total = 0.0
    for f in card.selected_:
        label = card.binners_[f]._assign(row[f].reset_index(drop=True)).iloc[0]  # noqa: F841
        total += points.query("feature == @f and bin == @label")["points"].iloc[0]
    assert total == pytest.approx(card.score(row)[0])
    assert card.coefficients()["sign_ok"].all()


def test_calibration_hits_target_and_keeps_ranking():
    p = np.random.default_rng(0).uniform(0.01, 0.5, 500)
    q, _ = calibration.calibrate_to_central_tendency(p, 0.05)
    assert q.mean() == pytest.approx(0.05)
    assert (np.argsort(p) == np.argsort(q)).all()


@pytest.mark.parametrize("asset_class,risk_weight", [
    ("corporate", 0.9232), ("mortgage", 0.5640), ("other_retail", 0.4577)])
def test_irb_matches_basel_illustrative_risk_weights(asset_class, risk_weight):
    rwa = capital.risk_weighted_assets(0.01, 0.45, 1.0, asset_class)
    assert rwa == pytest.approx(risk_weight, abs=5e-4)


def test_simulated_mean_loss_converges_to_expected_loss():
    losses = capital.simulate_losses(np.full(500, 0.03), 0.4, 100.0, n_sims=20_000)
    assert losses.mean() == pytest.approx(500 * 0.03 * 0.4 * 100, rel=0.05)
    s = capital.loss_summary(losses)
    assert s["expected_shortfall"] >= s["var"] > s["expected_loss"]


def test_pluto_tasche_no_defaults_closed_form():
    assert low_default.upper_bound_pd(0, 800, 0.9) == pytest.approx(1 - 0.1 ** (1 / 800))
    grades = low_default.pluto_tasche([100, 400, 300], [0, 0, 0], 0.9)
    assert grades[0] == pytest.approx(0.00287, abs=1e-5)
    assert (np.diff(grades) > 0).all()


def test_correlation_makes_the_bound_more_conservative():
    assert low_default.upper_bound_pd(1, 500, 0.9, 0.12) > low_default.upper_bound_pd(1, 500, 0.9)


def test_vasicek_density_and_quantile_agree():
    q = vasicek.quantile(0.9, 0.03, 0.15)
    mass, _ = quad(vasicek.density, 1e-12, q, args=(0.03, 0.15), limit=200)
    assert mass == pytest.approx(0.9, abs=1e-4)


def test_vasicek_fit_recovers_parameters():
    z = np.random.default_rng(3).standard_normal(20_000)
    pd_hat, rho_hat = vasicek.fit(vasicek.conditional_pd(0.04, 0.1, z))
    assert pd_hat == pytest.approx(0.04, rel=0.03)
    assert rho_hat == pytest.approx(0.1, rel=0.05)
    stressed = vasicek.conditional_pd(0.04, 0.1, 1.3)
    assert vasicek.implied_factor(stressed, 0.04, 0.1) == pytest.approx(1.3)


def test_workout_lgd_edge_cases():
    d = pd.DataFrame({"default_id": [1, 2], "ead": [100.0, 100.0]})
    cf = pd.DataFrame({"default_id": [1], "month": [12], "recovery": [110.0], "cost": [0.0]})
    out = lgd.workout_lgd(d, cf, annual_rate=0.10)
    assert out.tolist() == pytest.approx([0.0, 1.0])


def test_two_stage_lgd_predictions_are_bounded():
    d, cf = data.recoveries(800)
    d["lgd"] = lgd.workout_lgd(d, cf)
    d["log_ead"] = np.log(d["ead"])
    pred = lgd.TwoStageLGD(["collateral", "log_ead"]).fit(d).predict(d)
    assert pred.between(0, 1).all()
    assert pred[d.collateral == 1].mean() < pred[d.collateral == 0].mean()


def test_downturn_lgd_increases_with_stress():
    base = lgd.downturn_lgd(0.4, 0.02, 0.02, 0.1)
    assert lgd.downturn_lgd(0.4, 0.02, 0.08, 0.1) > base


def test_ccf_and_ead():
    df = pd.DataFrame({"limit": [100, 100], "drawn_ref": [40, 100], "ead": [70, 100]})
    ccf = ead.realised_ccf(df)
    assert ccf.iloc[0] == pytest.approx(0.5) and np.isnan(ccf.iloc[1])
    assert ead.exposure_at_default(100, 40, 0.5) == 70


def test_ifrs9_stages_and_ecl_ordering():
    assert ifrs9.stage([0, 45, 120, 0], [0.01, 0.01, 0.01, 0.05], 0.01).tolist() == [1, 2, 3, 2]
    path = [100, 70, 35]
    e1, e2, e3 = (ifrs9.ecl(s, 0.05, 0.5, path) for s in (1, 2, 3))
    assert e1 < e2 < e3 == 50
    table = ifrs9.scenario_weighted_ecl(1, 0.05, 0.5, path,
                                        {"base": (0.6, 0), "up": (0.1, -1), "down": (0.3, 1.5)})
    assert table["weighted_ecl"].sum() > 0


@pytest.mark.parametrize("method", ["annuity", "linear", "bullet"])
def test_schedules_repay_in_full(method):
    s = loans.amortisation_schedule(10_000, 0.24, 18, method)
    assert s["principal"].sum() == pytest.approx(10_000)
    assert s["closing"].iloc[-1] == pytest.approx(0, abs=1e-8)
    assert loans.effective_annual_rate(10_000, s["payment"]) == pytest.approx(1.02**12 - 1)
    assert loans.effective_annual_rate(10_000, s["payment"], 300) > 1.02**12 - 1
