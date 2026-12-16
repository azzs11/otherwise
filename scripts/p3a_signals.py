"""P3a: which observable validation signal tracks the truth?

On semi-synthetic Criteo (true tau known), fit a zoo of model variants and compute, on the
test set:
  truth:       PEHE, and rank quality = Spearman(tau_hat, tau)
  observable:  Qini, AUUC, tau-risk (IPW), BLP heterogeneity loading, |BLP het - 1|,
               GATES calibration error, |BLP ATE - diff-in-means|
For each (scenario, seed), measure Kendall agreement between each signal's model ranking and
the truth ranking, plus top-1 regret (PEHE of the model the signal picks vs the best).
Then compute the same signals on REAL Criteo, where only the observable side exists.

    CF_SAMPLE_SIZE=300000 uv run python scripts/p3a_signals.py
"""

from __future__ import annotations

import json
import os

import numpy as np
from scipy.stats import kendalltau, spearmanr

from counterfact.config import RunConfig
from counterfact.data import train_test_split_uplift
from counterfact.data.criteo import load_criteo
from counterfact.data.semisynthetic import make_semisynthetic
from counterfact.metrics import auuc, pehe, qini_coefficient
from counterfact.seed import set_seed
from counterfact.validation import blp, gates, tau_risk
from counterfact.zoo import model_zoo

SEEDS = [int(s) for s in os.environ.get("CF_SEEDS", "0,1,2").split(",")]
SCENARIOS = os.environ.get("CF_SCENARIOS", "heterogeneous,sparse").split(",")
# sign: +1 if larger is better, -1 if smaller is better
SIGNALS = {
    "qini": +1,
    "auuc": +1,
    "tau_risk": -1,
    "blp_het": +1,
    "blp_het_dist": -1,
    "gates_err": -1,
    "blp_ate_gap": -1,
}


def observable(tau_hat, t, y, p, seed):
    rng = np.random.default_rng(seed)
    b = blp(tau_hat, t, y, p)
    dim = float(y[t == 1].mean() - y[t == 0].mean())
    return {
        "qini": qini_coefficient(tau_hat, t, y, rng),
        "auuc": auuc(tau_hat, t, y, rng),
        "tau_risk": tau_risk(tau_hat, t, y, p),
        "blp_het": b.het,
        "blp_het_dist": abs(b.het - 1.0),
        "gates_err": gates(tau_hat, t, y, rng=rng).calibration_error,
        "blp_ate_gap": abs(float(np.mean(tau_hat)) - dim),
    }


def agreement(rows: list[dict], truth: str, truth_sign: int) -> dict[str, dict[str, float]]:
    out = {}
    tr = np.array([truth_sign * r[truth] for r in rows])
    best = min(r["pehe"] for r in rows)
    for sig, sign in SIGNALS.items():
        s = np.array([sign * r[sig] for r in rows])
        pick = rows[int(np.argmax(s))]
        out[sig] = {"kendall": float(kendalltau(s, tr).statistic), "regret": pick["pehe"] / best - 1}
    return out


def main() -> None:
    cfg = RunConfig()
    X_real = load_criteo(cfg.data_path, cfg.outcome, cfg.sample_size, cfg.seed)
    zoo = model_zoo()
    semi, agree = [], []
    for scenario in SCENARIOS:
        for seed in SEEDS:
            rng = set_seed(seed)
            d = make_semisynthetic(X_real.X, scenario, rng=rng)
            train, test = train_test_split_uplift(d, cfg.test_fraction, rng)
            p = float(train.t.mean())
            rows = []
            for name, make in zoo.items():
                tau_hat = make(seed).fit(train.X, train.t, train.y).predict_cate(test.X)
                r = {"scenario": scenario, "seed": seed, "model": name}
                r["pehe"] = pehe(tau_hat, test.tau)
                r["rank_truth"] = float(spearmanr(tau_hat, test.tau).statistic)
                r |= observable(tau_hat, test.t, test.y, p, seed)
                rows.append(r)
                print(
                    json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()}),
                    flush=True,
                )
            semi += rows
            for truth, sign in (("pehe", -1), ("rank_truth", +1)):
                for sig, v in agreement(rows, truth, sign).items():
                    agree.append({"scenario": scenario, "seed": seed, "truth": truth, "signal": sig, **v})

    # real Criteo: observable signals only
    rng = set_seed(cfg.seed)
    train, test = train_test_split_uplift(X_real, cfg.test_fraction, rng)
    p = float(train.t.mean())
    real = []
    for name, make in zoo.items():
        tau_hat = make(cfg.seed).fit(train.X, train.t, train.y).predict_cate(test.X)
        r = {"model": name} | observable(tau_hat, test.t, test.y, p, cfg.seed)
        real.append(r)
        print(
            "REAL",
            json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()}),
            flush=True,
        )

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.out_dir / f"p3a_signals_n{len(X_real)}.json"
    out.write_text(json.dumps({"seeds": SEEDS, "semi": semi, "agreement": agree, "real": real}, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
