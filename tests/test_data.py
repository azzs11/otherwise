import numpy as np
import pytest

from counterfact.data import UpliftData, train_test_split_uplift
from counterfact.data.criteo import FEATURES, load_criteo
from counterfact.data.synthetic import make_synthetic


def test_split_is_stratified_and_disjoint():
    d = make_synthetic(10_000, treat_prob=0.85, rng=np.random.default_rng(0))
    tr, te = train_test_split_uplift(d, 0.3, np.random.default_rng(0))
    assert len(tr) + len(te) == len(d)
    assert abs(tr.t.mean() - te.t.mean()) < 0.005


def test_rejects_nonbinary_treatment():
    with pytest.raises(ValueError):
        UpliftData(np.zeros((2, 1)), np.array([0, 2]), np.zeros(2))


def test_placebo_has_zero_tau():
    d = make_synthetic(100, effect="none")
    assert np.all(d.tau == 0)


def test_criteo_loader_on_fixture(tmp_path):
    rng = np.random.default_rng(0)
    n = 50
    cols = {f: rng.normal(size=n) for f in FEATURES}
    cols |= {
        "treatment": rng.integers(0, 2, n),
        "conversion": np.zeros(n, int),
        "visit": rng.integers(0, 2, n),
        "exposure": np.zeros(n, int),
    }
    import polars as pl

    path = tmp_path / "criteo.csv.gz"
    import gzip

    with gzip.open(path, "wb") as f:
        pl.DataFrame(cols).write_csv(f)
    d = load_criteo(path, sample_size=None)
    assert d.X.shape == (n, 12) and d.X.dtype == np.float32
    assert (tmp_path / "criteo.parquet").exists()
    np.testing.assert_array_equal(d.y, cols["visit"])
