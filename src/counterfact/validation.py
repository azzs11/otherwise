"""Observable validation signals for CATE models on randomised data.

None of these needs the unobservable counterfactual; all are unbiased under randomisation
with known propensity ``p``.

- ``blp``: best linear predictor test (credit: Chernozhukov, Demirer, Duflo & Fernandez-Val,
  "Generic ML inference on heterogeneous treatment effects"). Regress
  Y on [1, B(x), (T-p), (T-p)(S - mean S)] where S = tau_hat and B(x) is an optional baseline
  prediction. beta1 estimates the ATE; beta2 = 1 means S's heterogeneity is correctly scaled,
  beta2 = 0 means S carries no information about the effect.
- ``gates``: sorted group average treatment effects by tau_hat quantile; the mean absolute gap
  between predicted and observed group effects is a calibration error.
- ``tau_risk``: mean((Gamma - tau_hat)^2) with the IPW transformed outcome
  Gamma = Y (T - p) / (p (1 - p)). E[tau_risk] = PEHE^2 + C, where C does not depend on the
  model, so it ranks models like PEHE in expectation (Athey & Imbens, 2016; Schuler et al., 2018).
- ``stability``: agreement of independently trained members (mean pairwise Spearman, top-k overlap).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata


@dataclass(frozen=True)
class BLP:
    ate: float
    ate_se: float
    het: float  # beta2: 1 = well-scaled heterogeneity, 0 = none detected
    het_se: float


def _ols(Z: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS with HC1 robust standard errors."""
    beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
    resid = y - Z @ beta
    n, k = Z.shape
    bread = np.linalg.inv(Z.T @ Z)
    meat = (Z * resid[:, None] ** 2).T @ Z
    cov = bread @ meat @ bread * n / (n - k)
    return beta, np.sqrt(np.diag(cov))


def blp(tau_hat, t, y, p: float, baseline=None) -> BLP:
    s = np.asarray(tau_hat, dtype=float)
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    cols = [np.ones_like(y)]
    if baseline is not None:
        cols.append(np.asarray(baseline, dtype=float))
    cols += [t - p, (t - p) * (s - s.mean())]
    beta, se = _ols(np.column_stack(cols), y)
    return BLP(float(beta[-2]), float(se[-2]), float(beta[-1]), float(se[-1]))


@dataclass(frozen=True)
class GATES:
    predicted: np.ndarray
    observed: np.ndarray
    observed_se: np.ndarray
    calibration_error: float  # mean |predicted - observed| across groups


def gates(tau_hat, t, y, n_groups: int = 5, rng: np.random.Generator | None = None) -> GATES:
    s = np.asarray(tau_hat, dtype=float)
    t = np.asarray(t)
    y = np.asarray(y, dtype=float)
    jitter = (rng or np.random.default_rng(0)).random(len(s))
    order = np.lexsort((jitter, s))
    groups = np.array_split(order, n_groups)
    pred, obs, se = [], [], []
    for g in groups:
        yt, yc = y[g][t[g] == 1], y[g][t[g] == 0]
        pred.append(s[g].mean())
        obs.append(yt.mean() - yc.mean())
        se.append(np.sqrt(yt.var(ddof=1) / len(yt) + yc.var(ddof=1) / len(yc)))
    pred, obs, se = map(np.array, (pred, obs, se))
    return GATES(pred, obs, se, float(np.mean(np.abs(pred - obs))))


def transformed_outcome(t, y, p: float) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    return np.asarray(y, dtype=float) * (t - p) / (p * (1 - p))


def tau_risk(tau_hat, t, y, p: float) -> float:
    return float(np.mean((transformed_outcome(t, y, p) - np.asarray(tau_hat, dtype=float)) ** 2))


@dataclass(frozen=True)
class Stability:
    spearman: float  # mean pairwise rank correlation between members
    topk_overlap: float  # mean pairwise Jaccard of the top-k sets


def stability(member_preds: np.ndarray, top_fraction: float = 0.2) -> Stability:
    m = np.asarray(member_preds)
    if m.ndim != 2 or len(m) < 2:
        raise ValueError("need a (members, n) array with at least 2 members")
    k = max(1, int(top_fraction * m.shape[1]))
    tops = [set(np.argsort(-row)[:k]) for row in m]
    rho, jac = [], []
    for i in range(len(m)):
        for j in range(i + 1, len(m)):
            rho.append(float(np.corrcoef(rankdata(m[i]), rankdata(m[j]))[0, 1]))
            jac.append(len(tops[i] & tops[j]) / len(tops[i] | tops[j]))
    return Stability(float(np.mean(rho)), float(np.mean(jac)))


def paired_bootstrap(
    signal, preds: dict[str, np.ndarray], t, y, reference: str, n_boot: int = 200, rng=None
) -> dict[str, tuple[float, float, float]]:
    """Paired bootstrap of ``signal(pred, t, y) - signal(preds[reference], t, y)`` per model.

    Resamples units once per replicate and evaluates every model on the same resample, so the
    model-to-model noise cancels. Returns {model: (point, lo95, hi95)}.
    """
    rng = rng or np.random.default_rng(0)
    t = np.asarray(t)
    y = np.asarray(y)
    n = len(t)
    point = {k: signal(v, t, y) - signal(preds[reference], t, y) for k, v in preds.items()}
    draws: dict[str, list[float]] = {k: [] for k in preds}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        ref = signal(preds[reference][idx], t[idx], y[idx])
        for k, v in preds.items():
            draws[k].append(signal(v[idx], t[idx], y[idx]) - ref)
    out: dict[str, tuple[float, float, float]] = {}
    for k in preds:
        lo, hi = np.percentile(draws[k], [2.5, 97.5])
        out[k] = (float(point[k]), float(lo), float(hi))
    return out


# ---------------------------------------------------------------------------
# Nuisance-corrected signals: usable when treatment is NOT randomised in the
# validation data (e.g. selection bias in the logs), as long as the drivers of
# treatment are observed.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Nuisance:
    e: np.ndarray  # P(T=1 | x), cross-fitted, clipped
    mu0: np.ndarray  # E[Y | x, T=0]
    mu1: np.ndarray  # E[Y | x, T=1]

    @property
    def m(self) -> np.ndarray:  # E[Y | x]
        return self.e * self.mu1 + (1 - self.e) * self.mu0


MIN_CLASS_COUNT = 20


def _fit_predict(model, Xtr, ytr, Xte, binary: bool) -> np.ndarray:
    if binary:
        # Too few cases of the rarer class to fit (and early stopping's stratified split
        # needs >= 2 per class): fall back to the base rate. Happens with rare outcomes.
        if min(int(np.sum(ytr == 1)), int(np.sum(ytr == 0))) < MIN_CLASS_COUNT:
            return np.full(len(Xte), float(np.mean(ytr)) if len(ytr) else 0.0)
        return model.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    return model.fit(Xtr, ytr).predict(Xte)


def fit_nuisance(
    X: np.ndarray, t, y, n_folds: int = 2, seed: int = 0, clip: float = 0.01, max_iter: int = 200
) -> Nuisance:
    """Cross-fitted propensity and arm-wise outcome models (gradient boosting).

    Each unit's nuisance values come from models fit on the other folds, so the
    signals below are not biased by overfitting (Chernozhukov et al., 2018).
    """
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits

    t = np.asarray(t).astype(int)
    y = np.asarray(y, dtype=float)
    binary = bool(np.isin(y, (0.0, 1.0)).all())
    n = len(t)
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, n_folds, n)
    e, mu0, mu1 = np.empty(n), np.empty(n), np.empty(n)

    def clf():
        return HistGradientBoostingClassifier(
            max_iter=max_iter, random_state=seed, early_stopping=True  # pyright: ignore[reportArgumentType]
        )  # pyright: ignore[reportArgumentType]

    def reg():
        return HistGradientBoostingRegressor(
            max_iter=max_iter, random_state=seed, early_stopping=True  # pyright: ignore[reportArgumentType]
        )  # pyright: ignore[reportArgumentType]

    with threadpool_limits(1 if n < 100_000 else 4):
        for k in range(n_folds):
            tr, te = fold != k, fold == k
            e[te] = _fit_predict(clf(), X[tr], t[tr], X[te], binary=True)
            for arm, out in ((0, mu0), (1, mu1)):
                a = tr & (t == arm)
                out[te] = _fit_predict(clf() if binary else reg(), X[a], y[a], X[te], binary)
    return Nuisance(np.clip(e, clip, 1 - clip), mu0, mu1)


def dr_pseudo_outcome(t, y, nu: Nuisance) -> np.ndarray:
    """AIPW pseudo-outcome: unbiased for tau(x) if either the propensity or the outcome model is right."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    return nu.mu1 - nu.mu0 + t * (y - nu.mu1) / nu.e - (1 - t) * (y - nu.mu0) / (1 - nu.e)


def tau_risk_dr(tau_hat, t, y, nu: Nuisance) -> float:
    """Doubly-robust tau-risk (Saito & Yasui, 2020): mean((Gamma_DR - tau_hat)^2)."""
    return float(np.mean((dr_pseudo_outcome(t, y, nu) - np.asarray(tau_hat, dtype=float)) ** 2))


def tau_risk_ipw_estimated(tau_hat, t, y, nu: Nuisance) -> float:
    """IPW tau-risk with the estimated propensity e(x) instead of a constant p."""
    t = np.asarray(t, dtype=float)
    g = np.asarray(y, dtype=float) * (t - nu.e) / (nu.e * (1 - nu.e))
    return float(np.mean((g - np.asarray(tau_hat, dtype=float)) ** 2))


def r_loss(tau_hat, t, y, nu: Nuisance) -> float:
    """R-loss (Nie & Wager, 2021): mean(((Y - m(x)) - (T - e(x)) tau_hat(x))^2)."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    return float(np.mean(((y - nu.m) - (t - nu.e) * np.asarray(tau_hat, dtype=float)) ** 2))
