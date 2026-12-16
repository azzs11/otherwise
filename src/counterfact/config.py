"""Run configuration: one typed, validated object per experiment."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class RunConfig(BaseSettings):
    """Settings for a run. Every field can be overridden via env vars (prefix ``CF_``)."""

    model_config = SettingsConfigDict(env_prefix="CF_", extra="forbid")

    seed: int = 0
    data_path: Path = Path("data/raw/criteo-research-uplift-v2.1.csv.gz")
    outcome: str = Field("visit", pattern="^(visit|conversion)$")
    sample_size: int | None = Field(200_000, ge=1_000)
    test_fraction: float = Field(0.3, gt=0.0, lt=1.0)
    device: str = "cpu"
    out_dir: Path = Path("outputs")
