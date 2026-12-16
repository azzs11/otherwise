"""Run configuration: one typed, validated object per experiment."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class RunConfig(BaseSettings):
    """Settings for a run. Every field can be overridden via env vars (prefix ``CF_``)."""

    model_config = SettingsConfigDict(env_prefix="CF_", extra="forbid", populate_by_name=True)

    seed: int = 0
    data_path: Path = Path("data/raw/criteo-research-uplift-v2.1.csv.gz")
    outcome: str = Field("visit", pattern="^(visit|conversion)$")
    sample_size: int | None = Field(200_000, ge=1_000)
    test_fraction: float = Field(0.3, gt=0.0, lt=1.0)
    device: str = "cpu"
    out_dir: Path = Path("outputs")
    # experiment knobs (comma-separated lists, e.g. CF_SEEDS=0,1,2)
    seeds_csv: str = Field("0,1,2", alias="CF_SEEDS")
    scenarios_csv: str = Field("heterogeneous,sparse", alias="CF_SCENARIOS")
    members: int = Field(5, ge=2, alias="CF_MEMBERS")

    @property
    def seeds(self) -> list[int]:
        return [int(s) for s in self.seeds_csv.split(",") if s.strip()]

    @property
    def scenarios(self) -> list[str]:
        return [s.strip() for s in self.scenarios_csv.split(",") if s.strip()]
