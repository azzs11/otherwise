import numpy as np
import pytest

from counterfact.data.semisynthetic import SCENARIOS, make_semisynthetic


@pytest.fixture
def X():
    rng = np.random.default_rng(0)
    X = np.exp(rng.normal(size=(50_000, 12)))  # skewed, like Criteo
    # Criteo-like ties: several columns take a handful of values, mostly one value
    for j in (1, 3, 4, 5, 6, 8, 11):
        X[:, j] = np.where(rng.random(len(X)) < 0.9, 1.0, rng.integers(0, 5, len(X)))
    return X.astype(np.float32)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_base_rate_and_truth_shape(X, scenario):
    d = make_semisynthetic(X, scenario, base_rate=0.05, rng=np.random.default_rng(0))
    assert d.tau.shape == (len(X),)
    assert d.y[d.t == 0].mean() == pytest.approx(0.05, abs=0.01)
    assert d.t.mean() == pytest.approx(0.85, abs=0.01)


def test_placebo_is_exactly_zero(X):
    assert np.all(make_semisynthetic(X, "none").tau == 0)


def test_observed_ate_matches_true_ate(X):
    d = make_semisynthetic(X, "constant", strength=1.0, rng=np.random.default_rng(1))
    obs = d.y[d.t == 1].mean() - d.y[d.t == 0].mean()
    assert obs == pytest.approx(d.tau.mean(), abs=0.006)


def test_sparse_has_few_responders(X):
    d = make_semisynthetic(X, "sparse")
    assert (d.tau > 1e-6).mean() == pytest.approx(0.15, abs=0.01)


def test_heterogeneous_effect_has_real_spread(X):
    d = make_semisynthetic(X, "heterogeneous")
    assert d.tau.std() > 0.5 * abs(d.tau.mean()) and d.tau.std() > 0.01
    assert (d.tau < 0).mean() > 0.1  # sign-changing: some units are harmed


def test_realistic_is_mostly_positive_with_spread(X):
    d = make_semisynthetic(X, "realistic")
    assert d.tau.mean() > 0.01 and (d.tau < 0).mean() < 0.15 and d.tau.std() > 0.005


def test_latent_factor_shifts_outcomes_but_not_effects_or_features(X):
    u = np.random.default_rng(5).normal(size=len(X))
    a = make_semisynthetic(X, "constant", rng=np.random.default_rng(0))
    b = make_semisynthetic(X, "constant", rng=np.random.default_rng(0), latent=u)
    assert b.X.shape == a.X.shape  # U is not observable
    hi, lo = u > 1, u < -1
    assert b.y[hi].mean() > b.y[lo].mean() + 0.02
    assert np.corrcoef(b.tau, u)[0, 1] > 0  # effect varies with baseline on the probability scale
