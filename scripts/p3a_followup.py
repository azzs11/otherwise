"""P3a follow-up.

1. Sample-size sensitivity (semi-synthetic): fit the zoo once on a large sample and measure
   signal-truth agreement on test subsets of growing size. Is Qini weak only because of noise?
2. Real Criteo: paired-bootstrap 95% CIs on Qini and tau-risk differences against TARNet.
   Are the models distinguishable at all?

    CF_SAMPLE_SIZE=1000000 uv run python scripts/p3a_followup.py
"""

from __future__ import annotations

import json
import os

import numpy as np
from scipy.stats import kendalltau

from counterfact.config import RunConfig
from counterfact.data import train_test_split_uplift
from counterfact.data.criteo import load_criteo
from counterfact.data.semisynthetic import make_semisynthetic
from counterfact.metrics import pehe, qini_coefficient
from counterfact.provenance import provenance
from counterfact.report import _paired_bootstrap_indexed, _subset
from counterfact.seed import set_seed
from counterfact.validation import dr_pseudo_outcome, fit_nuisance, paired_bootstrap, tau_risk, tau_risk_dr
from counterfact.zoo import model_zoo

TEST_SIZES = [30_000, 100_000, 300_000]
N_SUB = int(os.environ.get("CF_NSUB", "10"))
N_BOOT = int(os.environ.get("CF_NBOOT", "200"))


def main() -> None:
    cfg = RunConfig()
    real = load_criteo(cfg.data_path, cfg.outcome, cfg.sample_size, cfg.seed)
    zoo = model_zoo()

    # 1. semi-synthetic sample-size sensitivity
    sens = []
    if cfg.outcome == "visit":  # the simulation does not depend on the outcome: run it once
        rng = set_seed(cfg.seed)
        d = make_semisynthetic(real.X, "heterogeneous", rng=rng)
        train, test = train_test_split_uplift(d, cfg.test_fraction, rng)
        p = float(train.t.mean())
        preds = {}
        for name, make in zoo.items():
            preds[name] = make(cfg.seed).fit(train.X, train.t, train.y).predict_cate(test.X)
            print("semi fitted", name, flush=True)
        names = list(preds)
        sub_rng = np.random.default_rng(cfg.seed)
        for n in TEST_SIZES:
            for rep in range(N_SUB):
                idx = sub_rng.choice(len(test), size=min(n, len(test)), replace=False)
                t, y, tau = test.t[idx], test.y[idx], test.tau[idx]
                truth = -np.array([pehe(preds[k][idx], tau) for k in names])
                q = np.array(
                    [qini_coefficient(preds[k][idx], t, y, np.random.default_rng(rep)) for k in names]
                )
                r = -np.array([tau_risk(preds[k][idx], t, y, p) for k in names])
                sens.append(
                    {
                        "n_test": len(idx),
                        "rep": rep,
                        "qini_kendall": float(kendalltau(q, truth).statistic),
                        "tau_risk_kendall": float(kendalltau(r, truth).statistic),
                    }
                )
            last = [s for s in sens if s["n_test"] == min(n, len(test))]
            print(
                n,
                "qini",
                np.mean([s["qini_kendall"] for s in last]).round(3),
                "tau_risk",
                np.mean([s["tau_risk_kendall"] for s in last]).round(3),
                flush=True,
            )

    # 2. real Criteo bootstrap CIs
    rng = set_seed(cfg.seed)
    train, test = train_test_split_uplift(real, cfg.test_fraction, rng)
    p = float(train.t.mean())
    rpreds = {}
    for name, make in zoo.items():
        rpreds[name] = make(cfg.seed).fit(train.X, train.t, train.y).predict_cate(test.X)
        print("real fitted", name, flush=True)
    cis = {
        "qini": paired_bootstrap(
            lambda s, t, y: qini_coefficient(s, t, y), rpreds, test.t, test.y, "TARNet", N_BOOT
        ),
        "tau_risk": paired_bootstrap(
            lambda s, t, y: tau_risk(s, t, y, p), rpreds, test.t, test.y, "TARNet", N_BOOT
        ),
    }
    # Criteo is not perfectly randomised (pooled tests; treatment AUC ~0.51 from the features),
    # so also report the doubly-robust tau-risk with cross-fitted nuisance models on the test set.
    nu = fit_nuisance(test.X, test.t, test.y, seed=cfg.seed)
    cis["dr_tau_risk"] = _paired_bootstrap_indexed(
        lambda s, t, y, idx=None: tau_risk_dr(s, t, y, nu if idx is None else _subset(nu, idx)),
        rpreds,
        test.t,
        test.y,
        "TARNet",
        N_BOOT,
        cfg.seed,
    )
    g = dr_pseudo_outcome(test.t, test.y, nu)
    ate = {
        "dim": float(test.y[test.t == 1].mean() - test.y[test.t == 0].mean()),
        "aipw": float(g.mean()),
        "aipw_se": float(g.std() / np.sqrt(len(g))),
        "mean_tau_hat": {k: float(v.mean()) for k, v in rpreds.items()},
    }
    print("ATE", json.dumps(ate))
    for sig, res in cis.items():
        for k, (pt, lo, hi) in res.items():
            print(f"{sig:9s} {k:20s} {pt:+.6f} [{lo:+.6f}, {hi:+.6f}]", "*" if lo > 0 or hi < 0 else "")

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cfg.out_dir / f"p3a_real_preds_{cfg.outcome}.npz",
        t=test.t,
        y=test.y,
        e=nu.e,
        ate_aipw=ate["aipw"],
        **rpreds,
    )
    out = cfg.out_dir / f"p3a_followup_{cfg.outcome}_n{len(real)}.json"
    out.write_text(
        json.dumps(
            {
                "provenance": provenance(cfg),
                "sensitivity": sens,
                "real_ci": cis,
                "ate": ate,
                "n_boot": N_BOOT,
            },
            indent=2,
        )
    )
    print("wrote", out)


if __name__ == "__main__":
    main()
