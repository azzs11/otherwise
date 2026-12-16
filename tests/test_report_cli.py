import json

import numpy as np
import polars as pl
import pytest

from counterfact.cli import main
from counterfact.report import validate_models


def _rct(n=40_000, seed=0, confounded=False):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    e = 1 / (1 + np.exp(-1.5 * X[:, 0])) if confounded else np.full(n, 0.5)
    t = (rng.random(n) < e).astype(int)
    tau = 0.1 + 0.1 * np.tanh(X[:, 1])
    y = (rng.random(n) < 0.2 + 0.1 * np.tanh(X[:, 0]) + t * tau).astype(float)
    good = tau + 0.01 * rng.normal(size=n)
    bad = rng.normal(0.1, 0.1, size=n)
    return X, t, y, {"good": good, "bad": bad}


def test_picks_the_good_model_on_an_rct():
    X, t, y, preds = _rct()
    rep = validate_models(preds, t, y, propensity=0.5, n_boot=50)
    assert rep.best == "good" and rep.primary_signal == "IPW tau-risk"
    assert [s.model for s in rep.scores if s.significantly_worse] == ["bad"]
    assert "significantly better" in rep.to_text()


def test_detects_confounding_and_switches_to_dr():
    X, t, y, preds = _rct(confounded=True)
    rep = validate_models(preds, t, y, X=X, n_boot=30)
    assert rep.randomised is False and rep.primary_signal == "DR tau-risk"
    assert rep.best == "good"
    assert any("not a clean randomised trial" in w for w in rep.warnings)


def test_randomised_data_passes_the_check():
    X, t, y, preds = _rct()
    rep = validate_models(preds, t, y, X=X, n_boot=20)
    assert rep.randomised is True and rep.primary_signal == "IPW tau-risk"


def test_warns_on_too_few_events():
    rng = np.random.default_rng(0)
    t = rng.integers(0, 2, 2000)
    y = (rng.random(2000) < 0.01).astype(float)
    rep = validate_models(
        {"a": rng.normal(size=2000), "b": rng.normal(size=2000)}, t, y, propensity=0.5, n_boot=20
    )
    assert any("outcome events" in w for w in rep.warnings)
    assert set(rep.tied_with_best) | {rep.best} == {"a", "b"}


@pytest.mark.parametrize(
    "kw,msg",
    [(dict(preds={}), "at least one"), (dict(preds={"a": np.zeros(3)}), "expected")],
)
def test_input_validation(kw, msg):
    with pytest.raises(ValueError, match=msg):
        validate_models(t=np.array([0, 1, 1, 0]), y=np.zeros(4), **kw)


def test_cli_end_to_end(tmp_path, capsys):
    X, t, y, preds = _rct(n=20_000)
    path = tmp_path / "preds.csv"
    pl.DataFrame({"t": t, "y": y, "x0": X[:, 0], **preds}).write_csv(path)
    out = tmp_path / "rep.json"
    code = main(
        [
            "validate",
            str(path),
            "--treatment",
            "t",
            "--outcome",
            "y",
            "--models",
            "good,bad",
            "--propensity",
            "0.5",
            "--n-boot",
            "30",
            "--json",
            str(out),
        ]
    )
    assert code == 0
    assert "Recommendation: good" in capsys.readouterr().out
    assert json.loads(out.read_text())["best"] == "good"


def test_cli_reports_missing_columns(tmp_path, capsys):
    path = tmp_path / "p.csv"
    pl.DataFrame({"t": [0, 1], "y": [0.0, 1.0]}).write_csv(path)
    assert main(["validate", str(path), "--treatment", "t", "--outcome", "nope"]) == 2
    assert "not found" in capsys.readouterr().err
