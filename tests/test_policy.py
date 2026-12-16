import numpy as np
import pytest

from counterfact.policy import budget_curve, decide, net_value, treat_budget, treat_conservative


def _rct(n=200_000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random(n)
    t = (rng.random(n) < 0.5).astype(int)
    tau = np.where(x > 0.5, 0.3, -0.05)
    y = (rng.random(n) < 0.1 + np.clip(t * tau, -0.1, None)).astype(float)
    return t, y, tau


def test_budget_treats_exact_share_and_top_scores():
    s = np.arange(10.0)
    tr = treat_budget(s, 0.3)
    assert tr.sum() == 3 and tr[-3:].all()


def test_conservative_is_subset_of_threshold():
    rng = np.random.default_rng(0)
    m, sd = rng.normal(size=1000), rng.random(1000)
    assert not np.any(treat_conservative(m, sd, 0.0, 1.0) & (m <= 0))


def test_oracle_threshold_beats_both_baselines():
    t, y, tau = _rct()
    d = decide("threshold", t, y, 0.5, cost=0.02, tau=tau)
    assert d.share_treated == pytest.approx(0.5, abs=0.01)
    assert d.gain_vs_treat_all > 0.01 and d.gain_vs_treat_none > 0.05


def test_cost_reduces_value_linearly():
    t, y, tau = _rct()
    tr = tau > 0
    assert net_value(tr, t, y, 0.5, 0.1) == pytest.approx(net_value(tr, t, y, 0.5, 0.0) - 0.1 * tr.mean())


def test_budget_curve_peaks_near_responder_share():
    t, y, tau = _rct()
    c = budget_curve(tau, t, y, 0.5)
    assert c.fraction[np.argmax(c.value)] == pytest.approx(0.5, abs=0.1)


@pytest.mark.parametrize(
    "kw,msg",
    [
        (dict(rule="nope", tau=np.zeros(3)), "unknown rule"),
        (dict(rule="threshold"), "needs tau"),
        (dict(rule="budget", tau=np.zeros(3)), "needs fraction"),
        (dict(rule="conservative", tau=np.zeros(3)), "needs std"),
    ],
)
def test_decide_validates_arguments(kw, msg):
    with pytest.raises(ValueError, match=msg):
        decide(t=np.array([0, 1, 1]), y=np.zeros(3), propensity=0.5, **kw)
