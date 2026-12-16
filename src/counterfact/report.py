"""Validate CATE / uplift models on your own data: the signals this project found trustworthy,
with paired-bootstrap confidence intervals and a plain-language recommendation.

Use from Python::

    from counterfact.report import validate_models
    rep = validate_models({"model_a": tau_a, "model_b": tau_b}, t, y, propensity=0.85)
    print(rep.to_text())

or from the shell: ``counterfact validate preds.csv --treatment t --outcome y``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from counterfact.metrics import qini_coefficient
from counterfact.validation import fit_nuisance, paired_bootstrap, tau_risk, tau_risk_dr

# below this many outcome events per arm, rank-based metrics are too noisy to separate models
MIN_EVENTS_PER_ARM = 500
# propensity AUC above this means treatment was not randomised with respect to the features
RANDOMISATION_AUC = 0.55


@dataclass
class ModelScore:
    model: str
    primary: float  # risk used for the recommendation (lower is better)
    primary_vs_best: tuple[float, float, float]  # (diff, lo95, hi95) vs the best model
    qini: float
    significantly_worse: bool


@dataclass
class ValidationReport:
    primary_signal: str
    n: int
    treated_share: float
    events: dict[str, int]
    randomised: bool | None  # None when no features were given to check
    propensity_auc: float | None
    scores: list[ModelScore]
    best: str
    tied_with_best: list[str]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_text(self) -> str:
        lines = [
            f"Validated {len(self.scores)} model(s) on {self.n:,} rows "
            f"({self.treated_share:.1%} treated; outcome events: {self.events['treated']:,} treated, "
            f"{self.events['control']:,} control).",
            f"Primary signal: {self.primary_signal} (lower is better).",
            "",
            f"{'model':28s} {self.primary_signal:>12s}   diff vs best [95% CI]          {'Qini':>9s}",
        ]
        for s in self.scores:
            d, lo, hi = s.primary_vs_best
            mark = "  worse" if s.significantly_worse else ""
            lines.append(
                f"{s.model:28s} {s.primary:12.6f}   {d:+.2e} [{lo:+.2e}, {hi:+.2e}] {s.qini:9.5f}{mark}"
            )
        lines.append("")
        if self.tied_with_best:
            lines.append(
                f"Recommendation: {self.best} has the lowest {self.primary_signal}, but it is not "
                f"significantly better than {', '.join(self.tied_with_best)}. Prefer the simplest of these."
            )
        else:
            lines.append(f"Recommendation: {self.best} is significantly better than every other model.")
        for w in self.warnings:
            lines.append(f"Warning: {w}")
        return "\n".join(lines)


def _auc(score: np.ndarray, label: np.ndarray) -> float:
    from scipy.stats import rankdata

    r = rankdata(score)
    n1 = int(label.sum())
    n0 = len(label) - n1
    return float((r[label == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def validate_models(
    preds: dict[str, np.ndarray],
    t,
    y,
    propensity: float | None = None,
    X: np.ndarray | None = None,
    n_boot: int = 200,
    seed: int = 0,
) -> ValidationReport:
    """Rank models by a tau-risk with paired-bootstrap CIs.

    - Randomised data with known ``propensity``: IPW tau-risk (no models needed).
    - Features ``X`` given: checks randomisation; if treatment depends on X, switches to the
      doubly-robust tau-risk with cross-fitted nuisance models (corrects observed selection only).
    """
    if not preds:
        raise ValueError("need at least one model's predictions")
    t = np.asarray(t).astype(int)
    y = np.asarray(y, dtype=float)
    n = len(t)
    for k, v in preds.items():
        if len(v) != n:
            raise ValueError(f"predictions for {k!r} have {len(v)} rows, expected {n}")
    if not np.isin(t, (0, 1)).all() or t.min() == t.max():
        raise ValueError("treatment must be 0/1 with both arms present")
    warnings: list[str] = []
    events = {"treated": int(y[t == 1].sum()), "control": int(y[t == 0].sum())}
    if np.isin(y, (0, 1)).all() and min(events.values()) < MIN_EVENTS_PER_ARM:
        warnings.append(
            f"only {min(events.values())} outcome events in the smaller arm; differences between models "
            "will rarely be significant. Collect more data before trusting a ranking."
        )

    randomised, auc, nu = None, None, None
    if X is not None:
        nu = fit_nuisance(np.asarray(X), t, y, seed=seed)
        auc = max(_auc(nu.e, t), 1 - _auc(nu.e, t))
        randomised = auc < RANDOMISATION_AUC
        if not randomised:
            warnings.append(
                f"treatment is predictable from the features (propensity AUC {auc:.2f}), so the data is "
                "not a clean randomised trial. Using the doubly-robust tau-risk, which corrects for "
                "selection on these features but NOT for unobserved confounders, missing outcomes or "
                "spillover."
            )

    if nu is not None and not randomised:
        name = "DR tau-risk"
        nu_ = nu

        def signal(s, tt, yy, idx=None):
            return tau_risk_dr(s, tt, yy, nu_ if idx is None else _subset(nu_, idx))

    else:
        p = float(propensity) if propensity is not None else float(t.mean())
        if propensity is None:
            warnings.append(f"no propensity given; assuming a randomised trial with P(treat) = {p:.3f}.")
        name = "IPW tau-risk"

        def signal(s, tt, yy, idx=None):
            return tau_risk(s, tt, yy, p)

    point = {k: signal(v, t, y) for k, v in preds.items()}
    best = min(point, key=lambda k: point[k])
    if name == "DR tau-risk":
        cis = _paired_bootstrap_indexed(signal, preds, t, y, best, n_boot, seed)
    else:
        cis = paired_bootstrap(
            lambda s, tt, yy: signal(s, tt, yy), preds, t, y, best, n_boot, np.random.default_rng(seed)
        )
    scores = []
    for k, v in preds.items():
        d, lo, hi = cis[k]
        scores.append(
            ModelScore(
                k, point[k], (d, lo, hi), qini_coefficient(v, t, y, np.random.default_rng(seed)), lo > 0
            )
        )
    scores.sort(key=lambda s: s.primary)
    tied = [s.model for s in scores if s.model != best and not s.significantly_worse]
    return ValidationReport(name, n, float(t.mean()), events, randomised, auc, scores, best, tied, warnings)


def _subset(nu, idx):
    from counterfact.validation import Nuisance

    return Nuisance(nu.e[idx], nu.mu0[idx], nu.mu1[idx])


def _paired_bootstrap_indexed(signal, preds, t, y, reference, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(t)
    point = {k: signal(v, t, y) - signal(preds[reference], t, y) for k, v in preds.items()}
    draws: dict[str, list[float]] = {k: [] for k in preds}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        ref = signal(preds[reference][idx], t[idx], y[idx], idx)
        for k, v in preds.items():
            draws[k].append(signal(v[idx], t[idx], y[idx], idx) - ref)
    out = {}
    for k in preds:
        lo, hi = np.percentile(draws[k], [2.5, 97.5])
        out[k] = (float(point[k]), float(lo), float(hi))
    return out
