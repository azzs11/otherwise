"""Property-based tests: invariants that must hold for any input."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from counterfact.metrics import auuc, policy_value, qini_coefficient, qini_curve
from counterfact.policy import treat_budget
from counterfact.validation import blp

seeds = st.integers(0, 10_000)


def _rct(seed, n=2000, p=0.5):
    rng = np.random.default_rng(seed)
    s = rng.normal(size=n)  # continuous scores: no ties
    t = (rng.random(n) < p).astype(int)
    t[0], t[1] = 0, 1  # both arms present
    y = (rng.random(n) < 0.2 + 0.1 * t * (s > 0)).astype(float)
    return s, t, y


@settings(max_examples=40, deadline=None)
@given(seeds, st.sampled_from(["exp", "affine", "cube"]))
def test_qini_invariant_to_monotone_transforms(seed, kind):
    s, t, y = _rct(seed)
    f = {"exp": np.exp, "affine": lambda v: 3 * v + 7, "cube": lambda v: v**3}[kind]
    assert np.isclose(qini_coefficient(s, t, y), qini_coefficient(f(s), t, y))
    assert np.isclose(auuc(s, t, y), auuc(f(s), t, y))


@settings(max_examples=40, deadline=None)
@given(seeds)
def test_qini_curve_endpoint_does_not_depend_on_score(seed):
    s, t, y = _rct(seed)
    a = qini_curve(s, t, y).value[-1]
    b = qini_curve(np.random.default_rng(seed + 1).normal(size=len(s)), t, y).value[-1]
    assert np.isclose(a, b)


@settings(max_examples=40, deadline=None)
@given(seeds, st.floats(0.1, 0.9))
def test_policy_value_treat_all_is_ipw_treated_mean(seed, p):
    s, t, y = _rct(seed, p=p)
    expected = np.mean(y * t / p)
    assert np.isclose(policy_value(np.ones(len(t)), t, y, p), expected)


@settings(max_examples=40, deadline=None)
@given(seeds, st.floats(0, 1))
def test_budget_treats_rounded_share(seed, frac):
    s = np.random.default_rng(seed).normal(size=997)
    tr = treat_budget(s, frac)
    assert tr.sum() == int(round(frac * len(s)))
    if 0 < tr.sum() < len(s):
        assert s[tr].min() >= s[~tr].max()


@settings(max_examples=25, deadline=None)
@given(seeds, st.floats(0.5, 5), st.floats(-1, 1))
def test_blp_het_scales_inversely_and_ignores_shift(seed, c, shift):
    s, t, y = _rct(seed)
    base = blp(s, t, y, float(t.mean()))
    moved = blp(c * s + shift, t, y, float(t.mean()))
    assert np.isclose(moved.het, base.het / c, rtol=1e-6, atol=1e-9)
