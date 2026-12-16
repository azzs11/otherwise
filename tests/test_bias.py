import numpy as np
import pytest

from counterfact.bias import KINDS, inject, selection
from counterfact.data.synthetic import make_synthetic


@pytest.fixture(scope="module")
def clean():
    d = make_synthetic(100_000, treat_prob=0.85, rng=np.random.default_rng(0))
    y = (d.y > np.median(d.y)).astype(np.float32)  # binary outcome
    from counterfact.data import UpliftData

    return UpliftData(d.X, d.t, y, np.clip(d.tau / 4, -1, 1))


@pytest.mark.parametrize("kind", KINDS)
def test_zero_strength_is_clean(clean, kind):
    b = inject(kind, clean, 0.0, 0.85, rng=np.random.default_rng(0))
    if kind in ("selection", "hidden_selection"):
        # rescaled keep-probs are all 1 at s=0
        assert len(b.data) == len(clean)
    assert b.data.t.mean() == pytest.approx(clean.t.mean(), abs=0.01)
    assert np.allclose(b.propensity, b.propensity[0], atol=0.02)


def test_selection_creates_covariate_dependent_propensity(clean):
    b = selection(clean, 2.0, 0.85, driver=0, rng=np.random.default_rng(0))
    x0 = b.data.X[:, 0]
    hi, lo = b.data.t[x0 > 1].mean(), b.data.t[x0 < -1].mean()
    assert hi > lo + 0.2
    assert np.corrcoef(b.propensity, x0)[0, 1] > 0.8


def test_hidden_selection_drops_driver(clean):
    b = inject("hidden_selection", clean, 2.0, 0.85)
    assert b.data.X.shape[1] == clean.X.shape[1] - 1


def test_missingness_inflates_treated_rate(clean):
    b = inject("outcome_missingness", clean, 1.0, 0.85)
    assert b.data.y[b.data.t == 1].mean() > clean.y[clean.t == 1].mean() + 0.05


def test_spillover_raises_only_controls(clean):
    b = inject("spillover", clean, 1.0, 0.85)
    assert b.data.y[b.data.t == 0].mean() > clean.y[clean.t == 0].mean()
    np.testing.assert_array_equal(b.data.y[b.data.t == 1], clean.y[clean.t == 1])
