"""Semi-synthetic uplift data: real Criteo covariates, simulated outcomes with a known effect.

The features keep the real data's joint distribution (skew, ties, correlations). Binary outcomes
are drawn from

    P(Y=1 | x, t) = sigmoid(b0 + f(x) + t * s * g(x))

so the ground-truth CATE is tau(x) = sigmoid(b0 + f + s*g) - sigmoid(b0 + f), on the same
probability-difference scale the models report. Treatment is randomised with probability ``p``,
as in the real trial. The intercept ``b0`` is set so the control base rate matches ``base_rate``.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from counterfact.data.dataset import UpliftData

SCENARIOS = ("heterogeneous", "constant", "none", "sparse", "realistic")


def _standardise(X: np.ndarray) -> np.ndarray:
    return (X - X.mean(0)) / (X.std(0) + 1e-6)


def make_semisynthetic(
    X: np.ndarray,
    scenario: str = "heterogeneous",
    strength: float = 1.0,
    base_rate: float = 0.05,
    p: float = 0.85,
    rng: np.random.Generator | None = None,
    latent: np.ndarray | None = None,
) -> UpliftData:
    """Simulate outcomes on real covariates ``X`` with a planted effect.

    ``latent`` (optional) is an unobserved factor that shifts every unit's baseline outcome; it is
    not part of the returned X, so no model can see it (used to build truly hidden confounding).

    Scenarios: ``heterogeneous`` (smooth, sign-changing), ``constant`` (same logit shift for
    everyone), ``none`` (placebo: tau = 0), ``sparse`` (only ~15% of units respond),
    ``realistic`` (ad-like: positive average lift, smooth heterogeneity, rarely negative).
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    rng = rng or np.random.default_rng(0)
    Z = _standardise(np.asarray(X, dtype=np.float64))
    # Most Criteo columns are near-constant (few distinct values, median == p99), so the
    # generating functions use only columns with real spread: f0, f2, f7, f9, f10.
    f = 0.8 * np.tanh(Z[:, 0]) + 0.5 * np.tanh(Z[:, 2]) * np.tanh(Z[:, 9]) - 0.3 * np.abs(np.tanh(Z[:, 7]))
    if latent is not None:
        f = f + 0.8 * np.tanh(np.asarray(latent, dtype=np.float64))
    if scenario == "heterogeneous":
        g = 0.9 * np.tanh(Z[:, 2]) + 0.6 * np.tanh(Z[:, 10]) + 0.2
    elif scenario == "realistic":
        # ad-like: a positive average lift that varies smoothly and is rarely negative
        g = 0.35 + 0.3 * np.tanh(Z[:, 2]) + 0.2 * np.tanh(Z[:, 10])
    elif scenario == "constant":
        g = np.full(len(Z), 0.5)
    elif scenario == "sparse":
        # rank-based so ties in the raw feature cannot collapse the responder set
        score = Z[:, 0] + 0.5 * Z[:, 2] + 1e-6 * rng.standard_normal(len(Z))
        g = np.where(score >= np.quantile(score, 0.85), 1.2, 0.0)
    else:
        g = np.zeros(len(Z))

    b0 = float(brentq(lambda b: expit(b + f).mean() - base_rate, -20, 20))  # type: ignore[arg-type]
    p0 = expit(b0 + f)
    p1 = expit(b0 + f + strength * g)
    t = (rng.random(len(Z)) < p).astype(np.int64)
    y = (rng.random(len(Z)) < np.where(t == 1, p1, p0)).astype(np.float32)
    return UpliftData(np.asarray(X, dtype=np.float32), t, y, (p1 - p0).astype(np.float32))
