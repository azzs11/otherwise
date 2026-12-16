from pathlib import Path

import numpy as np
import pytest

from counterfact.data import train_test_split_uplift
from counterfact.data.synthetic import make_synthetic
from counterfact.metrics import pehe
from counterfact.models import CATEEnsemble, CFRNet, Dragonnet, MetaLearner, TARNet
from counterfact.seed import set_seed


def _fit(model, effect):
    rng = set_seed(0)
    d = make_synthetic(8_000, effect=effect, rng=rng)
    tr, te = train_test_split_uplift(d, 0.25, rng)
    model.fit(tr.X, tr.t, tr.y)
    return model.predict_cate(te.X), te.tau


def test_tarnet_recovers_planted_effect():
    tau_hat, tau = _fit(TARNet(outcome="continuous", epochs=40, batch_size=256), "heterogeneous")
    assert pehe(tau_hat, tau) < 0.7 * pehe(np.full_like(tau, tau.mean()), tau)
    assert np.corrcoef(tau_hat, tau)[0, 1] > 0.7


def test_tarnet_placebo_near_zero():
    tau_hat, _ = _fit(TARNet(outcome="continuous", epochs=40, batch_size=256), "none")
    assert abs(tau_hat.mean()) < 0.1


def test_tlearner_recovers_planted_effect():
    tau_hat, tau = _fit(MetaLearner("t"), "heterogeneous")
    assert np.corrcoef(tau_hat, tau)[0, 1] > 0.7


def test_tarnet_is_deterministic():
    a, _ = _fit(TARNet(outcome="continuous", epochs=3), "constant")
    b, _ = _fit(TARNet(outcome="continuous", epochs=3), "constant")
    np.testing.assert_allclose(a, b)


DEEP = [TARNet, CFRNet, Dragonnet]


@pytest.mark.parametrize("cls", DEEP)
def test_deep_models_recover_effect_continuous(cls):
    tau_hat, tau = _fit(cls(outcome="continuous", epochs=40, batch_size=256), "heterogeneous")
    assert np.corrcoef(tau_hat, tau)[0, 1] > 0.7


@pytest.mark.parametrize("cls", DEEP)
def test_deep_models_binary_outputs_are_probability_differences(cls):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 4)).astype(np.float32)
    t = (rng.random(3000) < 0.8).astype(int)
    y = (rng.random(3000) < 0.1 + 0.2 * t * (X[:, 0] > 0)).astype(np.float32)
    m = cls(epochs=5).fit(X, t, y)
    tau = m.predict_cate(X)
    assert np.all(np.abs(tau) <= 1)
    assert np.corrcoef(tau, X[:, 0] > 0)[0, 1] > 0.3


def test_dragonnet_propensity_tracks_assignment():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5000, 4)).astype(np.float32)
    e = 1 / (1 + np.exp(-2 * X[:, 0]))
    t = (rng.random(5000) < e).astype(int)
    y = (X[:, 1] + t).astype(np.float32)
    m = Dragonnet(outcome="continuous", epochs=20).fit(X, t, y)
    assert np.corrcoef(m.predict_propensity(X), e)[0, 1] > 0.8


def test_ensemble_gives_positive_spread_and_mean():
    rng = set_seed(0)
    d = make_synthetic(3000, rng=rng)
    ens = CATEEnsemble(lambda s: TARNet(outcome="continuous", epochs=5, seed=s), n_members=3)
    ens.fit(d.X, d.t, d.y)
    mean, sd = ens.predict_interval(d.X)
    assert np.all(sd > 0)
    np.testing.assert_allclose(mean, ens.predict_members(d.X).mean(0))


@pytest.mark.parametrize("cls", DEEP)
def test_head_recalibration_matches_arm_means(cls):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20_000, 4)).astype(np.float32)
    t = (rng.random(20_000) < 0.85).astype(int)
    y = (rng.random(20_000) < 0.05 + 0.02 * t).astype(np.float32)
    m = cls(epochs=3).fit(X, t, y)
    p0, p1 = m.predict_outcomes(X)
    # under randomisation each head's mean over the WHOLE population should match its arm's mean
    assert p0.mean() == pytest.approx(y[t == 0].mean(), abs=3e-3)
    assert p1.mean() == pytest.approx(y[t == 1].mean(), abs=3e-3)


CRITEO = Path("data/raw/criteo-research-uplift-v2.1.csv.gz")


@pytest.mark.skipif(not CRITEO.exists(), reason="needs the Criteo dataset (make data)")
def test_recalibration_is_not_fooled_by_an_overfit_head_on_real_data():
    """Regression: calibrating each head on its own training units hid an overfit control head
    on real Criteo (0.0391 on its own units vs 0.0405 elsewhere) and shrank the ATE by ~18%.
    The population-mean effect must match the difference in means of the fitting data."""
    from counterfact.data.criteo import load_criteo

    d = load_criteo(CRITEO, sample_size=300_000, seed=0)
    tr, te = train_test_split_uplift(d, 0.3, np.random.default_rng(0))
    m = TARNet(seed=0).fit(tr.X, tr.t, tr.y)
    p0, p1 = m.predict_outcomes(te.X)  # new users: what the model is used for
    assert p0.mean() == pytest.approx(tr.y[tr.t == 0].mean(), abs=6e-4)
    assert p1.mean() == pytest.approx(tr.y[tr.t == 1].mean(), abs=6e-4)
