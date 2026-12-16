"""EconML meta-learners (S/T/X; Kuenzel et al., 2019) behind the project interface."""

from __future__ import annotations

import numpy as np
from econml.metalearners import SLearner, TLearner, XLearner
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

_KINDS = {"s": SLearner, "t": TLearner, "x": XLearner}


class MetaLearner:
    """Thin wrapper so EconML learners share the ``fit`` / ``predict_cate`` interface."""

    def __init__(self, kind: str = "t", seed: int = 0, max_iter: int = 200) -> None:
        if kind not in _KINDS:
            raise ValueError(f"kind must be one of {sorted(_KINDS)}")
        self.kind = kind
        self.name = f"{kind.upper()}-learner"
        reg = HistGradientBoostingRegressor(
            max_iter=max_iter, random_state=seed, early_stopping=True  # pyright: ignore[reportArgumentType]
        )  # pyright: ignore[reportArgumentType]
        if kind == "s":
            self._est = SLearner(overall_model=reg)
        elif kind == "t":
            self._est = TLearner(models=reg)
        else:
            prop = HistGradientBoostingClassifier(
                max_iter=max_iter,
                random_state=seed,
                early_stopping=True,  # pyright: ignore[reportArgumentType]
            )  # pyright: ignore[reportArgumentType]
            self._est = XLearner(models=reg, propensity_model=prop)  # pyright: ignore[reportArgumentType]

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> MetaLearner:
        # OpenMP over all cores is far slower for these fits (oversubscription; ~50x at n~2k)
        with threadpool_limits(_threads(len(X))):
            self._est.fit(y, t, X=X)
        return self

    def predict_cate(self, X: np.ndarray) -> np.ndarray:
        with threadpool_limits(_threads(len(X))):
            return np.asarray(self._est.effect(X)).ravel()


def _threads(n: int) -> int:
    return 1 if n < 100_000 else 4
