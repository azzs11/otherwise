"""Common interface every CATE estimator implements."""

from __future__ import annotations

from typing import Protocol

import numpy as np


class CATEEstimator(Protocol):
    name: str

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> CATEEstimator: ...

    def predict_cate(self, X: np.ndarray) -> np.ndarray: ...
