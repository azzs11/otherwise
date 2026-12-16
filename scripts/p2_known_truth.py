"""P2: correctness on known truth (semi-synthetic Criteo) plus a placebo control.

For each planted-effect scenario and each model, over several seeds:
- PEHE, compared with the PEHE of the best constant predictor (the true ATE) -> did the model
  learn *heterogeneity*, not just the average?
- ATE error, and correlation / rank correlation of tau_hat with the true tau.
- Placebo (tau = 0): the estimated mean effect should be within noise of 0.

    CF_SAMPLE_SIZE=300000 uv run python scripts/p2_known_truth.py
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
from scipy.stats import spearmanr

from counterfact.config import RunConfig
from counterfact.data import train_test_split_uplift
from counterfact.data.criteo import load_criteo
from counterfact.data.semisynthetic import SCENARIOS, make_semisynthetic
from counterfact.metrics import pehe, qini_coefficient
from counterfact.models import CFRNet, Dragonnet, MetaLearner, TARNet
from counterfact.seed import set_seed

SEEDS = [int(s) for s in os.environ.get("CF_SEEDS", "0,1,2").split(",")]
MODELS = {
    "T-learner": lambda s: MetaLearner("t", seed=s),
    "X-learner": lambda s: MetaLearner("x", seed=s),
    "TARNet": lambda s: TARNet(seed=s),
    "CFRNet": lambda s: CFRNet(seed=s),
    "Dragonnet": lambda s: Dragonnet(seed=s),
}


def main() -> None:
    cfg = RunConfig()
    X = load_criteo(cfg.data_path, cfg.outcome, cfg.sample_size, cfg.seed).X
    rows = []
    for scenario in SCENARIOS:
        for seed in SEEDS:
            rng = set_seed(seed)
            d = make_semisynthetic(X, scenario, rng=rng)
            train, test = train_test_split_uplift(d, cfg.test_fraction, rng)
            ate = float(test.tau.mean())
            naive = test.y[test.t == 1].mean() - test.y[test.t == 0].mean()
            se = np.sqrt(
                test.y[test.t == 1].var() / (test.t == 1).sum()
                + test.y[test.t == 0].var() / (test.t == 0).sum()
            )
            for name, make in MODELS.items():
                t0 = time.perf_counter()
                tau_hat = make(seed).fit(train.X, train.t, train.y).predict_cate(test.X)
                hetero = test.tau.std() > 0
                row = {
                    "scenario": scenario,
                    "seed": seed,
                    "model": name,
                    "true_ate": ate,
                    "ate_hat": float(tau_hat.mean()),
                    "ate_err": float(tau_hat.mean() - ate),
                    "naive_ate": float(naive),
                    "naive_se": float(se),
                    "pehe": pehe(tau_hat, test.tau),
                    "pehe_const_oracle": pehe(np.full_like(test.tau, ate), test.tau),
                    "pearson": float(np.corrcoef(tau_hat, test.tau)[0, 1]) if hetero else None,
                    "spearman": float(spearmanr(tau_hat, test.tau).statistic) if hetero else None,
                    "qini": qini_coefficient(tau_hat, test.t, test.y, np.random.default_rng(seed)),
                    "qini_oracle": qini_coefficient(test.tau, test.t, test.y, np.random.default_rng(seed)),
                    "seconds": time.perf_counter() - t0,
                }
                rows.append(row)
                print(
                    json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}),
                    flush=True,
                )

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.out_dir / f"p2_known_truth_n{len(X)}.json"
    out.write_text(
        json.dumps({"config": cfg.model_dump(mode="json"), "seeds": SEEDS, "rows": rows}, indent=2)
    )
    print("wrote", out)


if __name__ == "__main__":
    main()
