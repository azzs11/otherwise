"""Container for uplift data and a treatment-stratified split."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class UpliftData:
    """Features ``X``, binary treatment ``t``, outcome ``y``; ``tau`` is the true CATE when known."""

    X: np.ndarray
    t: np.ndarray
    y: np.ndarray
    tau: np.ndarray | None = None

    def __post_init__(self) -> None:
        n = len(self.X)
        if not (len(self.t) == len(self.y) == n):
            raise ValueError("X, t, y must have the same length")
        if self.tau is not None and len(self.tau) != n:
            raise ValueError("tau must match X in length")
        if not np.isin(self.t, (0, 1)).all():
            raise ValueError("treatment must be binary 0/1")

    def __len__(self) -> int:
        return len(self.X)

    def subset(self, idx: np.ndarray) -> UpliftData:
        tau = None if self.tau is None else self.tau[idx]
        return UpliftData(self.X[idx], self.t[idx], self.y[idx], tau)


def train_test_split_uplift(
    data: UpliftData, test_fraction: float, rng: np.random.Generator
) -> tuple[UpliftData, UpliftData]:
    """Split stratified on treatment so both arms keep their ratio in each part."""
    test_idx: list[np.ndarray] = []
    for arm in (0, 1):
        idx = np.flatnonzero(data.t == arm)
        rng.shuffle(idx)
        test_idx.append(idx[: int(round(len(idx) * test_fraction))])
    test = np.sort(np.concatenate(test_idx))
    train = np.setdiff1d(np.arange(len(data)), test, assume_unique=True)
    return data.subset(train), data.subset(test)
