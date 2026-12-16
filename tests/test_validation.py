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


@pytest.fixture(scope="module")
def confounded():
    """Observational data: treatment depends on x0, which also drives the outcome."""
    rng = np.random.default_rng(0)
    n = 60_000
    X = rng.normal(size=(n, 3))
    e = 1 / (1 + np.exp(-1.5 * X[:, 0]))
    t = (rng.random(n) < e).astype(int)
    tau = 0.1 + 0.08 * np.tanh(X[:, 1])
    base = 0.2 + 0.1 * np.tanh(X[:, 0])
    y = (rng.random(n) < base + t * tau).astype(float)
    return X, t, y, tau, e


def test_nuisance_recovers_propensity(confounded):
    from counterfact.validation import fit_nuisance

    X, t, y, _, e = confounded
    nu = fit_nuisance(X, t, y)
    assert np.corrcoef(nu.e, e)[0, 1] > 0.95


def test_dr_risk_differences_track_pehe_under_confounding(confounded):
    from counterfact.validation import fit_nuisance, r_loss, tau_risk_dr

    X, t, y, tau, _ = confounded
    nu = fit_nuisance(X, t, y)
    rng = np.random.default_rng(1)
    good, bad = tau + 0.02 * rng.normal(size=len(tau)), tau + 0.15 * rng.normal(size=len(tau))
    assert tau_risk_dr(tau, t, y, nu) < tau_risk_dr(good, t, y, nu) < tau_risk_dr(bad, t, y, nu)
    assert r_loss(tau, t, y, nu) < r_loss(bad, t, y, nu)
    # E[risk(a) - risk(b)] = PEHE(a)^2 - PEHE(b)^2
    d_risk = tau_risk_dr(bad, t, y, nu) - tau_risk_dr(tau, t, y, nu)
    d_pehe = np.mean((bad - tau) ** 2)
    assert d_risk == pytest.approx(d_pehe, rel=0.15)


def test_nuisance_handles_single_class_fold():
    from counterfact.validation import fit_nuisance

    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    t = rng.integers(0, 2, 200)
    nu = fit_nuisance(X, t, np.zeros(200))
    assert np.all(nu.mu0 == 0) and np.all(nu.mu1 == 0)


def test_nuisance_survives_rare_outcome():
    """Regression: a fold with a single positive crashed sklearn's early-stopping split."""
    from counterfact.validation import fit_nuisance

    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 2))
    t = rng.integers(0, 2, 3000)
    y = np.zeros(3000)
    y[:3] = 1.0  # three positives in total
    nu = fit_nuisance(X, t, y)
    assert np.all(np.isfinite(nu.mu0)) and np.all(np.isfinite(nu.mu1)) and np.all(np.isfinite(nu.e))
