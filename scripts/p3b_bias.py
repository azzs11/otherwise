"""P3b: do uplift metrics stay honest under structural bias, and do balanced DL models hold up?

Semi-synthetic Criteo (true tau known). Split clean data into train/test, then inject the same
kind and strength of bias into each part independently. Models are trained on the biased train.
For each model we record:
  practitioner view: Qini / AUUC on the BIASED test (what you would see in production logs)
  truth:             PEHE on the CLEAN test, and Qini on the CLEAN test
The question is whether the biased-test metric still ranks the models the way the truth does
(Kendall tau), and how far it drifts from the clean-test value.

    CF_SAMPLE_SIZE=200000 uv run python scripts/p3b_bias.py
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
from counterfact.models import CFRNet, Dragonnet, MetaLearner, TARNet
from counterfact.provenance import provenance
from counterfact.seed import set_seed

STRENGTHS = {
    "selection": [0.0, 0.5, 1.0, 2.0, 3.0],
    "hidden_selection": [0.0, 0.5, 1.0, 2.0, 3.0],
    "outcome_missingness": [0.0, 0.1, 0.25, 0.5, 1.0],
    "spillover": [0.0, 0.25, 0.5, 0.75, 1.0],
}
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
    rows, ranks = [], []
    for seed in cfg.seeds:
        rng = set_seed(seed)
        d = make_semisynthetic(X, "heterogeneous", rng=rng)
        train, test = train_test_split_uplift(d, cfg.test_fraction, rng)
        p = float(train.t.mean())
        for kind, strengths in STRENGTHS.items():
            for s in strengths:
                btr = inject(kind, train, s, p, rng=np.random.default_rng(seed + 1))
                bte = inject(kind, test, s, p, rng=np.random.default_rng(seed + 2))
                Xtr = btr.data.X
                drop = kind == "hidden_selection"
                Xte_b = bte.data.X
                Xte_c = np.delete(test.X, 0, axis=1) if drop else test.X
                pb = float(btr.data.t.mean())
                level = []
                for name, make in MODELS.items():
                    m = make(seed).fit(Xtr, btr.data.t, btr.data.y)
                    tb, tc = m.predict_cate(Xte_b), m.predict_cate(Xte_c)
                    er = np.random.default_rng(seed)
                    r = {
                        "seed": seed,
                        "kind": kind,
                        "strength": s,
                        "model": name,
                        "n_train": len(btr.data),
                        "p_biased": pb,
                        "qini_biased": qini_coefficient(tb, bte.data.t, bte.data.y, er),
                        "auuc_biased": auuc(tb, bte.data.t, bte.data.y, er),
                        "qini_clean": qini_coefficient(tc, test.t, test.y, er),
                        "auuc_clean": auuc(tc, test.t, test.y, er),
                        "pehe": pehe(tc, test.tau),
                        "ate_hat": float(tc.mean()),
                        "true_ate": float(test.tau.mean()),
                    }
                    level.append(r)
                    print(
                        json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()}),
                        flush=True,
                    )
                rows += level
                qb = np.array([r["qini_biased"] for r in level])
                for truth, vals in (
                    ("pehe", -np.array([r["pehe"] for r in level])),
                    ("qini_clean", np.array([r["qini_clean"] for r in level])),
                ):
                    ranks.append(
                        {
                            "seed": seed,
                            "kind": kind,
                            "strength": s,
                            "truth": truth,
                            "kendall": float(kendalltau(qb, vals).statistic),
                        }
                    )

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.out_dir / f"p3b_bias_n{len(X)}_s{'-'.join(map(str, cfg.seeds))}.json"
    out.write_text(
        json.dumps(
            {"provenance": provenance(cfg), "strengths": STRENGTHS, "rows": rows, "ranks": ranks}, indent=2
        )
    )
    print("wrote", out)


if __name__ == "__main__":
    main()
