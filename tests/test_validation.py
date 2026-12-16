import numpy as np
import pytest

from counterfact.validation import blp, gates, stability, tau_risk


@pytest.fixture(scope="module")
def rct():
    rng = np.random.default_rng(0)
    n = 400_000
    x = rng.normal(size=n)
    tau = 0.1 + 0.08 * np.tanh(x)
    t = (rng.random(n) < 0.85).astype(int)
    y = (rng.random(n) < 0.2 + t * tau).astype(float)
    return x, t, y, tau


def test_blp_oracle_is_calibrated(rct):
    _, t, y, tau = rct
    r = blp(tau, t, y, 0.85)
    assert r.ate == pytest.approx(tau.mean(), abs=3 * r.ate_se)
    assert r.het == pytest.approx(1.0, abs=3 * r.het_se)


def test_blp_detects_overscaled_and_useless_scores(rct):
    x, t, y, tau = rct
    assert blp(2 * tau, t, y, 0.85).het == pytest.approx(0.5, abs=0.15)
    noise = blp(np.random.default_rng(1).normal(size=len(t)), t, y, 0.85)
    assert abs(noise.het) < 3 * noise.het_se


def test_gates_oracle_small_error_and_monotone(rct):
    _, t, y, tau = rct
    g = gates(tau, t, y)
    assert g.calibration_error < 0.01
    assert np.all(np.diff(g.observed) > -2 * g.observed_se[1:])


def test_tau_risk_ranks_like_pehe(rct):
    _, t, y, tau = rct
    rng = np.random.default_rng(2)
    good = tau + 0.01 * rng.normal(size=len(tau))
    bad = tau + 0.1 * rng.normal(size=len(tau))
    assert tau_risk(tau, t, y, 0.85) < tau_risk(good, t, y, 0.85) < tau_risk(bad, t, y, 0.85)


def test_stability_identical_vs_independent():
    rng = np.random.default_rng(0)
    a = rng.normal(size=1000)
    assert stability(np.stack([a, a])).spearman == pytest.approx(1.0)
    s = stability(rng.normal(size=(3, 1000)))
    assert abs(s.spearman) < 0.1 and s.topk_overlap < 0.2


def test_paired_bootstrap_separates_good_from_bad(rct):
    from counterfact.validation import paired_bootstrap

    _, t, y, tau = rct
    n = 40_000
    t, y, tau = t[:n], y[:n], tau[:n]
    bad = tau + 0.3 * np.random.default_rng(3).normal(size=n)
    res = paired_bootstrap(
        lambda s, tt, yy: tau_risk(s, tt, yy, 0.85), {"good": tau, "bad": bad}, t, y, "good", 50
    )
    assert res["good"] == (0.0, 0.0, 0.0)
    assert res["bad"][1] > 0  # whole CI above zero: bad is significantly worse
