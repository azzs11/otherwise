"""P3c: which validation signal survives structural bias in the validation logs?

Design (a cleaner version of P3b):
- Several data-generating setups (scenario x base rate x effect strength) on real Criteo
  covariates, several seeds each. Each (setup, seed) is one independent unit.
- Per unit, train the 12-model zoo once on CLEAN data. Truth = each model's PEHE on the clean
  test set.
- Corrupt only the validation (test) logs with each bias type at increasing strength.
- Score every model with each observable signal on the corrupted logs and measure how well the
  signal's ranking agrees with the truth (Kendall tau) and the regret of the model it picks.
- Signals: Qini, AUUC, IPW tau-risk with constant p (randomisation assumed), IPW tau-risk with an
  estimated propensity, DR tau-risk and R-loss (both with cross-fitted nuisance models). Under
  "hidden" selection, the nuisance models cannot see the driving feature.

    CF_SAMPLE_SIZE=200000 CF_SEEDS=0,1,2,3 uv run python scripts/p3c_signal_robustness.py
"""

from __future__ import annotations

import json

import numpy as np
from scipy.stats import kendalltau

from counterfact.bias import inject
from counterfact.config import RunConfig
from counterfact.data import train_test_split_uplift
from counterfact.data.criteo import load_criteo
from counterfact.data.semisynthetic import make_semisynthetic
from counterfact.metrics import auuc, pehe, qini_coefficient
from counterfact.provenance import provenance
from counterfact.seed import set_seed
from counterfact.validation import fit_nuisance, r_loss, tau_risk, tau_risk_dr, tau_risk_ipw_estimated
from counterfact.zoo import model_zoo

SETUPS = [  # (name, scenario, base_rate, strength)
    ("heterogeneous", "heterogeneous", 0.05, 1.0),
    ("sparse", "sparse", 0.05, 1.0),
    ("realistic", "realistic", 0.05, 1.0),
    ("realistic-rare", "realistic", 0.01, 1.0),
    ("weak-effect", "heterogeneous", 0.05, 0.5),
]
STRENGTHS = {
    "selection": [0.0, 1.0, 2.0, 3.0],
    "hidden_selection": [0.0, 1.0, 2.0, 3.0],
    "outcome_missingness": [0.0, 0.25, 0.5, 1.0],
    "spillover": [0.0, 0.33, 0.67, 1.0],
}
# sign: +1 if larger is better
SIGNALS = {"qini": +1, "auuc": +1, "ipw_const": -1, "ipw_est": -1, "dr": -1, "r_loss": -1}


def main() -> None:
    cfg = RunConfig()
    X = load_criteo(cfg.data_path, cfg.outcome, cfg.sample_size, cfg.seed).X
    zoo = model_zoo()
    rows = []
    for setup, scenario, base_rate, strength in SETUPS:
        for seed in cfg.seeds:
            rng = set_seed(seed)
            d = make_semisynthetic(X, scenario, strength=strength, base_rate=base_rate, rng=rng)
            train, test = train_test_split_uplift(d, cfg.test_fraction, rng)
            p = float(train.t.mean())
            preds = {
                name: make(seed).fit(train.X, train.t, train.y).predict_cate(test.X)
                for name, make in zoo.items()
            }
            names = list(preds)
            truth = np.array([pehe(preds[k], test.tau) for k in names])
            print(f"{setup} seed={seed} fitted; best={names[int(np.argmin(truth))]}", flush=True)
            for kind, levels in STRENGTHS.items():
                for s in levels:
                    b = inject(kind, test, s, p, rng=np.random.default_rng(seed + 7))
                    bt, by, idx = b.data.t, b.data.y, b.kept
                    Xn = np.delete(test.X[idx], 0, axis=1) if kind == "hidden_selection" else test.X[idx]
                    nu = fit_nuisance(Xn, bt, by, seed=seed)
                    pb = float(bt.mean())
                    scores = {sig: [] for sig in SIGNALS}
                    for k in names:
                        th = preds[k][idx]
                        er = np.random.default_rng(seed)
                        scores["qini"].append(qini_coefficient(th, bt, by, er))
                        scores["auuc"].append(auuc(th, bt, by, er))
                        scores["ipw_const"].append(tau_risk(th, bt, by, pb))
                        scores["ipw_est"].append(tau_risk_ipw_estimated(th, bt, by, nu))
                        scores["dr"].append(tau_risk_dr(th, bt, by, nu))
                        scores["r_loss"].append(r_loss(th, bt, by, nu))
                    for sig, sign in SIGNALS.items():
                        v = sign * np.array(scores[sig])
                        pick = int(np.argmax(v))
                        rows.append(
                            {
                                "setup": setup,
                                "seed": seed,
                                "kind": kind,
                                "strength": s,
                                "signal": sig,
                                "kendall": float(kendalltau(v, -truth).statistic),  # type: ignore[attr-defined]
                                "regret": float(truth[pick] / truth.min() - 1),
                                "picked": names[pick],
                                "n_val": len(idx),
                            }
                        )
            last = [r for r in rows if r["setup"] == setup and r["seed"] == seed and r["strength"] == 0.0]
            print(
                "  clean:",
                {r["signal"]: round(r["kendall"], 2) for r in last if r["kind"] == "selection"},
                flush=True,
            )

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.out_dir / f"p3c_signal_robustness_n{len(X)}_s{'-'.join(map(str, cfg.seeds))}.json"
    out.write_text(
        json.dumps({"provenance": provenance(cfg), "setups": SETUPS, "strengths": STRENGTHS, "rows": rows})
    )
    print("wrote", out)


if __name__ == "__main__":
    main()
