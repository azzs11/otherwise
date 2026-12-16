"""P0: reproduce meta-learner and TARNet baselines on Criteo; report Qini / AUUC.

uv run python scripts/p0_baselines.py            # 200k-row subsample
CF_SAMPLE_SIZE=1000000 uv run python scripts/p0_baselines.py
"""

from __future__ import annotations

import json
import time

import numpy as np

from counterfact.config import RunConfig
from counterfact.data import train_test_split_uplift
from counterfact.data.criteo import load_criteo
from counterfact.metrics import auuc, policy_value, qini_coefficient
from counterfact.models import MetaLearner, TARNet
from counterfact.provenance import provenance
from counterfact.seed import set_seed


def main() -> None:
    cfg = RunConfig()
    rng = set_seed(cfg.seed)
    data = load_criteo(cfg.data_path, cfg.outcome, cfg.sample_size, cfg.seed)
    train, test = train_test_split_uplift(data, cfg.test_fraction, rng)
    p = float(train.t.mean())
    print(
        f"n_train={len(train)} n_test={len(test)} p(treat)={p:.3f} "
        f"ate_naive={test.y[test.t == 1].mean() - test.y[test.t == 0].mean():.5f}"
    )

    models = [
        MetaLearner("s", seed=cfg.seed),
        MetaLearner("t", seed=cfg.seed),
        MetaLearner("x", seed=cfg.seed),
        TARNet(outcome="binary", seed=cfg.seed, device=cfg.device),
    ]
    results = {}
    eval_rng = np.random.default_rng(cfg.seed)
    for m in models:
        t0 = time.perf_counter()
        m.fit(train.X, train.t, train.y)
        tau = m.predict_cate(test.X)
        r = {
            "qini": qini_coefficient(tau, test.t, test.y, eval_rng),
            "auuc": auuc(tau, test.t, test.y, eval_rng),
            "policy_value_tau>0": policy_value(tau > 0, test.t, test.y, p),
            "fit_seconds": time.perf_counter() - t0,
        }
        results[m.name] = r
        print(m.name, {k: round(v, 6) for k, v in r.items()})
    results["_reference"] = {
        "treat_all": policy_value(np.ones(len(test)), test.t, test.y, p),
        "treat_none": policy_value(np.zeros(len(test)), test.t, test.y, p),
    }
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.out_dir / f"p0_{cfg.outcome}_n{len(data)}_seed{cfg.seed}.json"
    out.write_text(json.dumps({"provenance": provenance(cfg), "results": results}, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
