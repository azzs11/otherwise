import numpy as np
import pytest

from counterfact.config import RunConfig
from counterfact.metrics import qini_curve
from counterfact.policy import budget_curve
from counterfact.viz import plot_budget, plot_qini


def test_config_reads_env(monkeypatch):
    monkeypatch.setenv("CF_SAMPLE_SIZE", "5000")
    monkeypatch.setenv("CF_OUTCOME", "conversion")
    cfg = RunConfig()
    assert cfg.sample_size == 5000 and cfg.outcome == "conversion"


def test_config_rejects_bad_outcome(monkeypatch):
    monkeypatch.setenv("CF_OUTCOME", "revenue")
    with pytest.raises(ValueError):
        RunConfig()


def test_plots_write_files(tmp_path):
    rng = np.random.default_rng(0)
    s, t, y = rng.normal(size=500), rng.integers(0, 2, 500), rng.integers(0, 2, 500)
    plot_qini({"m": qini_curve(s, t, y)}, tmp_path / "q.png")
    plot_budget({"m": budget_curve(s, t, y, 0.5, n_points=5)}, tmp_path / "b.png")
    assert (tmp_path / "q.png").stat().st_size > 1000 and (tmp_path / "b.png").stat().st_size > 1000


def test_config_list_knobs(monkeypatch):
    monkeypatch.setenv("CF_SEEDS", "3,4")
    monkeypatch.setenv("CF_SCENARIOS", "sparse")
    monkeypatch.setenv("CF_MEMBERS", "2")
    cfg = RunConfig()
    assert cfg.seeds == [3, 4] and cfg.scenarios == ["sparse"] and cfg.members == 2


def test_provenance_records_commit_and_config():
    from counterfact.provenance import provenance

    p = provenance(RunConfig())
    assert p["git_commit"] and len(p["git_commit"]) == 40
    assert p["config"]["seed"] == 0 and "torch" in p["packages"]
