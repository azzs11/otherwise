"""EconML meta-learners (S/T/X; Kuenzel et al., 2019) behind the project interface."""

from __future__ import annotations

import numpy as np
from econml.metalearners import SLearner, TLearner, XLearner
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

_KINDS = {"s": SLearner, "t": TLearner, "x": XLearner}


class MetaLearner:
    """Thin wrapper so EconML learners share the ``fit`` / ``predict_cate`` interface."""

    def __init__(self, kind: str = "t", seed: int = 0, max_iter: int = 200) -> None:
        if kind not in _KINDS:
            raise ValueError(f"kind must be one of {sorted(_KINDS)}")
        self.kind = kind
        self.name = f"{kind.upper()}-learner"
        reg = HistGradientBoostingRegressor(max_iter=max_iter, random_state=seed)
        if kind == "s":
            self._est = SLearner(overall_model=reg)
        elif kind == "t":
            self._est = TLearner(models=reg)
        else:
            prop = HistGradientBoostingClassifier(max_iter=max_iter, random_state=seed)
            self._est = XLearner(models=reg, propensity_model=prop)

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> MetaLearner:
        self._est.fit(y, t, X=X)
        return self

    def predict_cate(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self._est.effect(X)).ravel()
