"""Decision layer: turn CATE estimates into who-to-treat decisions and value them.

Three rules:
- ``threshold``: treat when the estimated effect exceeds the per-unit cost of treating
  (expressed in outcome units).
- ``budget``: treat the top ``fraction`` of units by estimated effect.
- ``conservative``: treat only when the lower confidence bound ``mean - z * std`` exceeds the cost.

Values are IPW estimates on randomised data, net of the treatment cost:
    net(pi) = E[Y(pi(x))] - cost * P(pi(x) = 1)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from counterfact.metrics import policy_value


def treat_threshold(tau: np.ndarray, cost: float = 0.0) -> np.ndarray:
    return np.asarray(tau) > cost


def treat_budget(score: np.ndarray, fraction: float, rng: np.random.Generator | None = None) -> np.ndarray:
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be in [0, 1]")
    score = np.asarray(score, dtype=float)
    k = int(round(fraction * len(score)))
    jitter = (rng or np.random.default_rng(0)).random(len(score))
    order = np.lexsort((jitter, -score))
    treat = np.zeros(len(score), dtype=bool)
    treat[order[:k]] = True
    return treat


def treat_conservative(mean: np.ndarray, std: np.ndarray, cost: float = 0.0, z: float = 1.0) -> np.ndarray:
    return np.asarray(mean) - z * np.asarray(std) > cost


def net_value(treat, t, y, propensity, cost: float = 0.0) -> float:
    treat = np.asarray(treat, dtype=bool)
    return policy_value(treat, t, y, propensity) - cost * float(treat.mean())


@dataclass(frozen=True)
class BudgetCurve:
    fraction: np.ndarray
    value: np.ndarray  # net policy value at each budget


def budget_curve(score, t, y, propensity, cost: float = 0.0, n_points: int = 21, rng=None) -> BudgetCurve:
    """Net policy value as a function of the share of the population treated."""
    fr = np.linspace(0.0, 1.0, n_points)
    vals = np.array([net_value(treat_budget(score, f, rng), t, y, propensity, cost) for f in fr])
    return BudgetCurve(fr, vals)


@dataclass(frozen=True)
class Decision:
    rule: str
    treat: np.ndarray
    share_treated: float
    net_value: float
    gain_vs_treat_all: float
    gain_vs_treat_none: float


def decide(
    rule: str,
    t,
    y,
    propensity,
    cost: float = 0.0,
    tau: np.ndarray | None = None,
    std: np.ndarray | None = None,
    fraction: float | None = None,
    z: float = 1.0,
) -> Decision:
    """Apply a rule and report its net value against the treat-all / treat-none baselines."""
    if rule not in ("threshold", "budget", "conservative"):
        raise ValueError(f"unknown rule {rule!r}")
    if tau is None:
        raise ValueError(f"rule {rule!r} needs tau")
    if rule == "threshold":
        treat = treat_threshold(tau, cost)
    elif rule == "budget":
        if fraction is None:
            raise ValueError("rule 'budget' needs fraction")
        treat = treat_budget(tau, fraction)
    else:
        if std is None:
            raise ValueError("rule 'conservative' needs std")
        treat = treat_conservative(tau, std, cost, z)
    n = len(np.asarray(t))
    v = net_value(treat, t, y, propensity, cost)
    v_all = net_value(np.ones(n, bool), t, y, propensity, cost)
    v_none = net_value(np.zeros(n, bool), t, y, propensity, cost)
    return Decision(rule, treat, float(treat.mean()), v, v - v_all, v - v_none)
