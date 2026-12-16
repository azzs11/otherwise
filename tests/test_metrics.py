import numpy as np
import pytest

from counterfact.metrics import auuc, pehe, policy_value, qini_coefficient, qini_curve


def _rct(n=20_000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random(n)
    t = (rng.random(n) < 0.5).astype(int)
    tau = np.where(x > 0.5, 0.3, 0.0)  # only half the population responds
    y = (rng.random(n) < 0.1 + t * tau).astype(float)
    return x, t, y, tau


def test_oracle_beats_random_and_reverse():
    x, t, y, tau = _rct()
    rng = np.random.default_rng(1)
    good = qini_coefficient(tau, t, y, rng)
    rand = qini_coefficient(rng.random(len(x)), t, y, rng)
    bad = qini_coefficient(-tau, t, y, rng)
    # analytic oracle Qini: 0.5*0.5*0.075 + 0.5*0.075 - 0.5*0.075 = 0.01875
    assert good == pytest.approx(0.01875, abs=0.003)
    assert abs(rand) < 0.004
    assert bad < 0
    assert auuc(tau, t, y, rng) > auuc(-tau, t, y, rng)


def test_qini_curve_endpoints():
    x, t, y, _ = _rct()
    c = qini_curve(x, t, y)
    assert c.fraction[0] == 0 and c.fraction[-1] == 1
    assert c.value[0] == 0
    ate = y[t == 1].mean() - y[t == 0].mean()
    assert c.value[-1] == pytest.approx(ate * t.mean(), rel=1e-9)


def test_policy_value_matches_arm_means():
    _, t, y, tau = _rct(200_000)
    assert policy_value(np.ones_like(t), t, y, 0.5) == pytest.approx(y[t == 1].mean(), abs=0.01)
    assert policy_value(np.zeros_like(t), t, y, 0.5) == pytest.approx(y[t == 0].mean(), abs=0.01)
    assert policy_value(tau > 0, t, y, 0.5) > policy_value(np.zeros_like(t), t, y, 0.5)


def test_pehe_zero_on_truth():
    assert pehe([1.0, 2.0], [1.0, 2.0]) == 0.0
