"""P1: end-to-end deep CATE system on Criteo.

Fits ensembles (for uncertainty) of TARNet, CFRNet and Dragonnet, plus a bootstrapped
T-learner baseline. Scores them by Qini / AUUC and turns their estimates into decisions under
three rules (threshold, budget, conservative). Writes JSON results and figures to ``outputs/``.

    CF_SAMPLE_SIZE=500000 uv run python scripts/p1_system.py
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

from counterfact.config import RunConfig
from counterfact.data import train_test_split_uplift
from counterfact.data.criteo import load_criteo
from counterfact.metrics import auuc, qini_coefficient, qini_curve
from counterfact.models import CATEEnsemble, CFRNet, Dragonnet, MetaLearner, TARNet
from counterfact.policy import budget_curve, decide
from counterfact.seed import set_seed
from counterfact.viz import plot_budget, plot_qini

N_MEMBERS = int(os.environ.get("CF_MEMBERS", "5"))


def main() -> None:
    cfg = RunConfig()
    rng = set_seed(cfg.seed)
    data = load_criteo(cfg.data_path, cfg.outcome, cfg.sample_size, cfg.seed)
    train, test = train_test_split_uplift(data, cfg.test_fraction, rng)
    p = float(train.t.mean())
    print(f"n_train={len(train)} n_test={len(test)} p={p:.3f}", flush=True)

    deep_kw = dict(outcome="binary", device=cfg.device)
    systems = {
        "T-learner": CATEEnsemble(
            lambda s: MetaLearner("t", seed=s), N_MEMBERS, bootstrap=True, seed=cfg.seed
        ),
        "TARNet": CATEEnsemble(lambda s: TARNet(seed=s, **deep_kw), N_MEMBERS, seed=cfg.seed),
        "CFRNet": CATEEnsemble(lambda s: CFRNet(seed=s, **deep_kw), N_MEMBERS, seed=cfg.seed),
        "Dragonnet": CATEEnsemble(lambda s: Dragonnet(seed=s, **deep_kw), N_MEMBERS, seed=cfg.seed),
    }
    tag = f"{cfg.outcome}_n{len(data)}_seed{cfg.seed}"
    results, qinis, budgets = {}, {}, {}
    for name, ens in systems.items():
        t0 = time.perf_counter()
        ens.fit(train.X, train.t, train.y)
        mean, sd = ens.predict_interval(test.X)
        members = ens.predict_members(test.X)
        er = np.random.default_rng(cfg.seed)
        member_qini = [qini_coefficient(m, test.t, test.y, er) for m in members]
        r = {
            "qini": qini_coefficient(mean, test.t, test.y, er),
            "auuc": auuc(mean, test.t, test.y, er),
            "qini_member_mean": float(np.mean(member_qini)),
            "qini_member_sd": float(np.std(member_qini, ddof=1)),
            "tau_mean": float(mean.mean()),
            "tau_sd_median": float(np.median(sd)),
            "fit_seconds": time.perf_counter() - t0,
            "decisions": {},
        }
        for label, kw in {
            "threshold_cost0": dict(rule="threshold", tau=mean),
            "budget_30pct": dict(rule="budget", tau=mean, fraction=0.3),
            "conservative_z1": dict(rule="conservative", tau=mean, std=sd, z=1.0),
        }.items():
            d = decide(t=test.t, y=test.y, propensity=p, **kw)
            r["decisions"][label] = {
                "share_treated": d.share_treated,
                "net_value": d.net_value,
                "gain_vs_treat_all": d.gain_vs_treat_all,
                "gain_vs_treat_none": d.gain_vs_treat_none,
            }
        results[name] = r
        qinis[name] = qini_curve(mean, test.t, test.y, np.random.default_rng(cfg.seed))
        budgets[name] = budget_curve(mean, test.t, test.y, p, rng=np.random.default_rng(cfg.seed))
        print(name, json.dumps({k: v for k, v in r.items() if k != "decisions"}), flush=True)

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / f"p1_{tag}.json").write_text(
        json.dumps(
            {"config": cfg.model_dump(mode="json"), "members": N_MEMBERS, "results": results}, indent=2
        )
    )
    plot_qini(
        qinis,
        cfg.out_dir / "figures" / f"p1_qini_{tag}.png",
        f"Qini, Criteo ({cfg.outcome}, n={len(data):,})",
    )
    plot_budget(budgets, cfg.out_dir / "figures" / f"p1_budget_{tag}.png")
    print("done", tag)


if __name__ == "__main__":
    main()
