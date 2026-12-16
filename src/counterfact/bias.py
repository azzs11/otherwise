"""Inject structural bias into clean randomised data, at a controllable strength.

Each injector takes clean RCT data and returns a biased version that resembles common
real-world failures, plus what is needed to keep the truth on hand:

- ``selection``: covariate-dependent subsampling of each arm, so P(T=1 | x) varies with x.
  This is observed confounding (the driver is in X).
- ``selection`` with ``drop_driver=True``: same selection, but the driving feature is then
  removed from X. This is unobserved confounding.
- ``outcome_missingness``: records go missing with a probability that depends on (T, Y), i.e.
  outcome-dependent selection (e.g. treated non-converters drop out of the logs).
- ``spillover``: control outcomes are contaminated by part of their own treatment effect
  (interference / leakage). Needs a known tau, so it is semi-synthetic only.

``strength = 0`` returns data distributed exactly as the clean RCT.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from counterfact.data.dataset import UpliftData

KINDS = ("selection", "hidden_selection", "outcome_missingness", "spillover")


@dataclass(frozen=True)
class Biased:
    data: UpliftData
    propensity: np.ndarray  # true P(T=1 | x) after the injection
    kept: np.ndarray  # indices of the clean rows that survived


def _z(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-9)


def selection(
    data: UpliftData, strength: float, p: float, driver: int = 0, drop_driver: bool = False, rng=None
) -> Biased:
    """Keep treated units with prob sigmoid(s*z) and controls with prob sigmoid(-s*z), rescaled to
    max 1, where z is the standardised driver feature. The true propensity becomes
    p k1 / (p k1 + (1-p) k0)."""
    rng = rng or np.random.default_rng(0)
    z = _z(np.asarray(data.X[:, driver], dtype=float))
    k1 = expit(strength * z)
    k0 = expit(-strength * z)
    k1, k0 = k1 / k1.max(), k0 / k0.max()
    keep_prob = np.where(data.t == 1, k1, k0)
    kept = np.flatnonzero(rng.random(len(z)) < keep_prob)
    e = p * k1 / (p * k1 + (1 - p) * k0)
    sub = data.subset(kept)
    if drop_driver:
        X = np.delete(sub.X, driver, axis=1)
        sub = UpliftData(X, sub.t, sub.y, sub.tau)
    return Biased(sub, e[kept], kept)


def outcome_missingness(data: UpliftData, strength: float, p: float, rng=None) -> Biased:
    """Drop treated non-converters with prob 1 - exp(-strength): treated outcomes look better
    than they are (a typical logging failure)."""
    rng = rng or np.random.default_rng(0)
    drop_prob = np.where((data.t == 1) & (data.y == 0), 1 - np.exp(-strength), 0.0)
    kept = np.flatnonzero(rng.random(len(data)) >= drop_prob)
    sub = data.subset(kept)
    return Biased(sub, np.full(len(kept), np.mean(sub.t)), kept)


def spillover(data: UpliftData, strength: float, p: float, rng=None) -> Biased:
    """Each control unit converts with extra probability strength * max(tau, 0), as if treated
    neighbours leaked part of the effect. ``strength`` in [0, 1] is the leaked share."""
    if data.tau is None:
        raise ValueError("spillover needs known tau (semi-synthetic data)")
    if not 0.0 <= strength <= 1.0:
        raise ValueError("spillover strength is a share in [0, 1]")
    rng = rng or np.random.default_rng(0)
    leak = (data.t == 0) & (rng.random(len(data)) < strength * np.clip(data.tau, 0, None))
    y = np.where(leak, 1.0, data.y).astype(data.y.dtype)
    kept = np.arange(len(data))
    return Biased(UpliftData(data.X, data.t, y, data.tau), np.full(len(data), p), kept)


def inject(kind: str, data: UpliftData, strength: float, p: float, rng=None) -> Biased:
    if kind == "selection":
        return selection(data, strength, p, rng=rng)
    if kind == "hidden_selection":
        return selection(data, strength, p, drop_driver=True, rng=rng)
    if kind == "outcome_missingness":
        return outcome_missingness(data, strength, p, rng=rng)
    if kind == "spillover":
        return spillover(data, strength, p, rng=rng)
    raise ValueError(f"kind must be one of {KINDS}")
