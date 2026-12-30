import numpy as np
import pytest
from scipy.stats import binomtest, ks_2samp
from sklearn.metrics import roc_auc_score

from credit_risk import validation as v


@pytest.fixture
def sample():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.2, 2000)
    return y, np.round(rng.normal(y * 0.8, 1), 1)      # rounding creates ties


def test_auc_matches_scikit_learn_with_ties(sample):
    assert v.auc(*sample) == pytest.approx(roc_auc_score(*sample))


def test_ks_matches_two_sample_statistic(sample):
    y, s = sample
    assert v.ks_statistic(y, s) == pytest.approx(ks_2samp(s[y == 1], s[y == 0]).statistic)


def test_binomial_matches_scipy():
    expected = binomtest(12, 400, 0.02, alternative="greater").pvalue
    assert v.binomial_test(12, 400, 0.02) == pytest.approx(expected)


def test_jeffreys_flags_underestimation():
    assert v.jeffreys_test(40, 1000, 0.01) < 0.01 < v.jeffreys_test(8, 1000, 0.01)


def test_psi_zero_for_identical_and_large_for_shift():
    x = np.random.default_rng(1).normal(size=5000)
    assert v.psi(x, x) == pytest.approx(0, abs=1e-12)
    assert v.psi(x, x + 1) > 0.25


def test_somers_d_equals_gini_for_binary(sample):
    y, s = sample
    assert v.somers_d(y, s) == pytest.approx(v.gini(y, s))


def test_confusion_counts():
    r = v.classification_report([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9], 0.5)
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (1, 1, 1, 1)


@pytest.mark.parametrize("y,s", [([0, 0], [1, 2]), ([0, 2], [1, 2]), ([0, 1], [1, np.nan])])
def test_invalid_inputs_are_rejected(y, s):
    with pytest.raises(ValueError):
        v.auc(y, s)
