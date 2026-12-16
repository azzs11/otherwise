import numpy as np

from counterfact.data import train_test_split_uplift
from counterfact.data.synthetic import make_synthetic
from counterfact.metrics import pehe
from counterfact.models import MetaLearner, TARNet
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
