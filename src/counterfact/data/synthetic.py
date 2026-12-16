"""Simulated uplift data with a planted, known treatment effect."""

from __future__ import annotations

import numpy as np

from counterfact.data.dataset import UpliftData


def make_synthetic(
    n: int,
    n_features: int = 8,
    effect: str = "heterogeneous",
    treat_prob: float = 0.5,
    noise: float = 0.5,
    rng: np.random.Generator | None = None,
) -> UpliftData:
    """Randomised trial with continuous outcome and known CATE ``tau(x)``.

    ``effect`` is ``"heterogeneous"`` (tau depends on x), ``"constant"`` (tau = 1),
    or ``"none"`` (tau = 0, a placebo).
    """
    rng = rng or np.random.default_rng(0)
    X = rng.normal(size=(n, n_features)).astype(np.float32)
    mu0 = np.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2 - X[:, 2]
    if effect == "heterogeneous":
        tau = 1.0 + 2.0 * (X[:, 3] > 0) - X[:, 4]
    elif effect == "constant":
        tau = np.ones(n)
    elif effect == "none":
        tau = np.zeros(n)
    else:
        raise ValueError(f"unknown effect {effect!r}")
    t = (rng.random(n) < treat_prob).astype(np.int64)
    y = mu0 + t * tau + noise * rng.normal(size=n)
    return UpliftData(X, t, y.astype(np.float32), tau.astype(np.float32))
