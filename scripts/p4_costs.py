"""When does targeting pay? Net policy value vs treatment cost on real Criteo.

Uses saved test-set predictions (from p3a_followup.py), with IPW weights from the saved
estimated propensity. For each per-unit treatment cost c
(in visits), the threshold rule treats units with tau_hat > c. It is compared with the best
blanket policy, max(treat-all, treat-none), with a paired bootstrap 95% CI on the gain.
Because the rule thresholds on the *level* of tau_hat, it rewards well-calibrated effect
scales; Qini ignores scale entirely.

    uv run python scripts/p4_costs.py outputs/p3a_real_preds.npz
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

# costs as multiples of the measured average effect, so visit and conversion are comparable
COST_MULTIPLES = [0.0, 0.2, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]
SHOW = ["T-learner", "X-learner", "TARNet", "TARNet(nocal)", "CFRNet(a=0.1)", "Dragonnet"]
N_BOOT = 200


def main() -> None:
    z = np.load(sys.argv[1])
    t, y = z["t"].astype(bool), z["y"].astype(float)
    # estimated propensity when saved (Criteo is not perfectly randomised), else the constant share
    p = np.clip(z["e"], 0.01, 0.99) if "e" in z.files else np.full(len(t), t.mean())
    models = [k for k in z.files if k not in ("t", "y", "e", "ate_aipw")]
    n = len(t)
    # per-unit IPW contributions: value(pi) = mean(c1 * pi + c0 * (1 - pi))
    c1 = np.where(t, y / p, 0.0)
    c0 = np.where(~t, y / (1 - p), 0.0)
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, n, n) for _ in range(N_BOOT)]

    def net(treat, cost, idx=None):
        if idx is not None:
            treat, a1, a0 = treat[idx], c1[idx], c0[idx]
        else:
            a1, a0 = c1, c0
        return float(np.mean(a1 * treat + a0 * (1 - treat)) - cost * treat.mean())

    ate = float(z["ate_aipw"]) if "ate_aipw" in z.files else float(y[t].mean() - y[~t].mean())
    rows = []
    for mult in COST_MULTIPLES:
        cost = mult * ate
        ones, zeros = np.ones(n), np.zeros(n)
        base = max(net(ones, cost), net(zeros, cost))
        base_b = [max(net(ones, cost, i), net(zeros, cost, i)) for i in boots]
        rows.append(
            {
                "cost": cost,
                "cost_x_ate": mult,
                "model": "best blanket",
                "share": float(net(ones, cost) > net(zeros, cost)),
                "gain": 0.0,
                "lo": 0.0,
                "hi": 0.0,
            }
        )
        for m in models:
            treat = (z[m] > cost).astype(float)
            g = net(treat, cost) - base
            gb = [net(treat, cost, i) - b for i, b in zip(boots, base_b, strict=True)]
            lo, hi = np.percentile(gb, [2.5, 97.5])
            rows.append(
                {
                    "cost": cost,
                    "cost_x_ate": mult,
                    "model": m,
                    "share": float(treat.mean()),
                    "gain": g,
                    "lo": float(lo),
                    "hi": float(hi),
                }
            )
            if m in SHOW:
                star = "*" if lo > 0 else ("-" if hi < 0 else "")
                print(
                    f"c={mult:<4}x {m:15s} share={treat.mean():.3f} gain={g:+.5f} [{lo:+.5f},{hi:+.5f}]{star}"
                )

    out = Path("outputs")
    tag = Path(sys.argv[1]).stem.replace("p3a_real_preds_", "") or "visit"
    (out / f"p4_costs_{tag}.json").write_text(json.dumps(rows, indent=2))
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in SHOW:
        r = [x for x in rows if x["model"] == m]
        ax.plot([x["cost_x_ate"] for x in r], [x["gain"] for x in r], marker="o", ms=3, label=m)
        ax.fill_between([x["cost_x_ate"] for x in r], [x["lo"] for x in r], [x["hi"] for x in r], alpha=0.12)
    ax.axhline(0, color="k", lw=1, ls="--", label="best blanket policy")
    ax.set(
        xlabel="cost of treating one user (multiples of the average effect)",
        ylabel="net gain over best blanket policy",
        title="When does targeting pay? (real Criteo, 95% CI)",
    )
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    (out / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "figures" / f"p4_costs_{tag}.png", dpi=150)
    print(f"wrote outputs/p4_costs_{tag}.json and its figure")


if __name__ == "__main__":
    main()
