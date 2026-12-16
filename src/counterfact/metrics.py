"""Uplift evaluation: Qini / uplift curves, AUUC, and policy value (RCT, IPW).

All curves rank units by predicted uplift (highest first) and are evaluated on a
grid of targeted fractions in [0, 1]. Ties in the score are broken randomly via
the supplied generator so the curve does not depend on input order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Curve:
    fraction: np.ndarray  # share of population targeted, starts at 0
    value: np.ndarray  # curve value at that fraction


def _ranked_cumsums(score, t, y, rng):
    rng = rng or np.random.default_rng(0)
    jitter = rng.random(len(score))
    order = np.lexsort((jitter, -np.asarray(score, dtype=float)))
    t = np.asarray(t)[order]
    y = np.asarray(y, dtype=float)[order]
    n_t = np.concatenate([[0], np.cumsum(t)])
    n_c = np.concatenate([[0], np.cumsum(1 - t)])
    y_t = np.concatenate([[0.0], np.cumsum(y * t)])
    y_c = np.concatenate([[0.0], np.cumsum(y * (1 - t))])
    return n_t, n_c, y_t, y_c


def qini_curve(score, t, y, rng=None) -> Curve:
    """Qini curve: incremental outcomes in the treated group, per total population.

    Q(k) = [Y_t(k) - Y_c(k) * N_t(k) / N_c(k)] / N, with N_c(k)=0 treated as 0 control mass.
    """
    n_t, n_c, y_t, y_c = _ranked_cumsums(score, t, y, rng)
    n = len(n_t) - 1
    ratio = np.divide(n_t, n_c, out=np.zeros_like(n_t, dtype=float), where=n_c > 0)
    q = (y_t - y_c * ratio) / n
    return Curve(np.arange(n + 1) / n, q)


def uplift_curve(score, t, y, rng=None) -> Curve:
    """Uplift (gain) curve: (mean_t(k) - mean_c(k)) * k / N."""
    n_t, n_c, y_t, y_c = _ranked_cumsums(score, t, y, rng)
    n = len(n_t) - 1
    m_t = np.divide(y_t, n_t, out=np.zeros_like(y_t), where=n_t > 0)
    m_c = np.divide(y_c, n_c, out=np.zeros_like(y_c), where=n_c > 0)
    k = np.arange(n + 1)
    return Curve(k / n, (m_t - m_c) * k / n)


def _area(c: Curve) -> float:
    return float(np.trapezoid(c.value, c.fraction))


def auuc(score, t, y, rng=None) -> float:
    """Area under the uplift curve minus the area under random targeting."""
    c = uplift_curve(score, t, y, rng)
    return _area(c) - 0.5 * float(c.value[-1])


def qini_coefficient(score, t, y, rng=None) -> float:
    """Area between the Qini curve and the random-targeting diagonal."""
    c = qini_curve(score, t, y, rng)
    return _area(c) - 0.5 * float(c.value[-1])


def policy_value(treat: np.ndarray, t, y, propensity: float | np.ndarray) -> float:
    """IPW estimate of the mean outcome if units were treated according to ``treat``.

    Valid for randomised data with known ``propensity`` = P(T=1 | x).
    """
    treat = np.asarray(treat).astype(bool)
    t = np.asarray(t).astype(bool)
    y = np.asarray(y, dtype=float)
    p = np.broadcast_to(np.asarray(propensity, dtype=float), y.shape)
    w = np.where(t, 1.0 / p, 1.0 / (1.0 - p))
    return float(np.mean(y * w * (treat == t)))


def pehe(tau_hat, tau) -> float:
    """Root precision in estimating heterogeneous effects (needs known ``tau``)."""
    return float(np.sqrt(np.mean((np.asarray(tau_hat) - np.asarray(tau)) ** 2)))
