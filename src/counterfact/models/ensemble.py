"""Uncertainty on CATE estimates via an ensemble of independently seeded members.

For neural models this is a deep ensemble (Lakshminarayanan et al., 2017); with
``bootstrap=True`` each member also sees a bootstrap resample, which suits meta-learners
whose fit is otherwise deterministic.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from counterfact.models.base import CATEEstimator


class CATEEnsemble:
    def __init__(
        self,
        factory: Callable[[int], CATEEstimator],
        n_members: int = 5,
        bootstrap: bool = False,
        seed: int = 0,
    ):
        if n_members < 2:
            raise ValueError("need at least 2 members for an uncertainty estimate")
        self.factory, self.n_members, self.bootstrap, self.seed = factory, n_members, bootstrap, seed
        self.name = f"{factory(0).name}x{n_members}"

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> CATEEnsemble:
        rng = np.random.default_rng(self.seed)
        self.members_: list[CATEEstimator] = []
        for k in range(self.n_members):
            m = self.factory(self.seed + k)
            if self.bootstrap:
                idx = rng.integers(0, len(X), len(X))
                m.fit(X[idx], t[idx], y[idx])
            else:
                m.fit(X, t, y)
            self.members_.append(m)
        return self

    def predict_members(self, X: np.ndarray) -> np.ndarray:
        return np.stack([m.predict_cate(X) for m in self.members_])

    def predict_cate(self, X: np.ndarray) -> np.ndarray:
        return self.predict_members(X).mean(0)

    def predict_interval(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mean and standard deviation of member predictions."""
        p = self.predict_members(X)
        return p.mean(0), p.std(0, ddof=1)
