"""Loader for the Criteo Uplift v2.1 dataset (Diemert et al., 2018).

Columns: f0..f11 (dense float features), treatment, conversion, visit, exposure.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from counterfact.data.dataset import UpliftData

FEATURES = [f"f{i}" for i in range(12)]
URL = "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz"


def load_criteo(
    path: str | Path,
    outcome: str = "visit",
    sample_size: int | None = None,
    seed: int = 0,
) -> UpliftData:
    """Load Criteo, optionally as a uniform random subsample of ``sample_size`` rows."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; download it from {URL}")
    if outcome not in ("visit", "conversion"):
        raise ValueError("outcome must be 'visit' or 'conversion'")

    cache = path.with_suffix("").with_suffix(".parquet")
    if not cache.exists():
        pl.read_csv(path, schema_overrides={c: pl.Float32 for c in FEATURES}).write_parquet(cache)
    df = pl.read_parquet(cache, columns=[*FEATURES, "treatment", outcome])
    if sample_size is not None and sample_size < df.height:
        df = df.sample(n=sample_size, seed=seed, shuffle=True)

    return UpliftData(
        X=df.select(FEATURES).to_numpy().astype(np.float32),
        t=df["treatment"].to_numpy().astype(np.int64),
        y=df[outcome].to_numpy().astype(np.float32),
    )
