"""Summarise P3c: per (bias kind, strength, signal), the mean Kendall agreement with the truth and
the mean regret, with 95% bootstrap CIs over independent (setup, seed) units. Writes a markdown
table and a figure.

    uv run python scripts/p3c_report.py outputs/p3c_signal_robustness_n200000_s0-1-2-3.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

LABELS = {
    "qini": "Qini",
    "auuc": "AUUC",
    "ipw_const": "IPW tau-risk (constant p)",
    "ipw_est": "IPW tau-risk (estimated e(x))",
    "dr": "DR tau-risk",
    "r_loss": "R-loss",
}
KINDS = {
    "selection": "Observed selection",
    "hidden_selection": "Confounder with proxies (R² 0.92)",
    "latent_confounder": "Truly latent confounder",
    "outcome_missingness": "Outcome-dependent missingness",
    "spillover": "Spillover",
}


def boot_ci(v: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(lo), float(hi)


def summarise(rows: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (kind, s, sig), g in rows.groupby(["kind", "strength", "signal"]):
        k = g.kendall.to_numpy()
        r = g.regret.to_numpy()
        klo, khi = boot_ci(k)
        rlo, rhi = boot_ci(r)
        out.append(
            {
                "kind": kind,
                "strength": s,
                "signal": sig,
                "kendall": k.mean(),
                "k_lo": klo,
                "k_hi": khi,
                "regret": r.mean(),
                "r_lo": rlo,
                "r_hi": rhi,
                "units": len(g),
            }
        )
    return pd.DataFrame(out)


def main() -> None:
    d = json.loads(Path(sys.argv[1]).read_text())
    rows = pd.DataFrame(d["rows"])
    summ = summarise(rows)
    by_setup = rows[rows.strength == 0].drop_duplicates(["setup", "seed", "signal"])
    clean = by_setup.groupby(["setup", "signal"]).kendall.mean().unstack().round(2)

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 5, figsize=(21, 4.2), sharey=True)
    pal = dict(zip(LABELS, sns.color_palette("tab10", len(LABELS)), strict=False))
    for ax, (kind, title) in zip(axes, KINDS.items(), strict=True):
        g = summ[summ.kind == kind]
        for sig in LABELS:
            h = g[g.signal == sig].sort_values("strength")
            ax.plot(h.strength, h.kendall, marker="o", ms=3, color=pal[sig], label=LABELS[sig])
            ax.fill_between(h.strength, h.k_lo, h.k_hi, color=pal[sig], alpha=0.12)
        ax.axhline(0, color="k", lw=0.8)
        ax.set(title=title, xlabel="bias strength", ylim=(-0.6, 1.0))
    axes[0].set_ylabel("Kendall tau with true ranking (12 models)")
    axes[-1].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Which validation signal survives bias in the logs? (5 setups x 4 seeds, 95% CI)")
    fig.tight_layout()
    Path("outputs/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig("outputs/figures/p3c_signal_robustness.png", dpi=150)

    pivot = summ.assign(
        cell=lambda x: x.kendall.map("{:.2f}".format)
        + " ["
        + x.k_lo.map("{:.2f}".format)
        + ", "
        + x.k_hi.map("{:.2f}".format)
        + "]"
    )
    table = pivot.pivot_table(index=["kind", "strength"], columns="signal", values="cell", aggfunc="first")
    regret = summ.pivot_table(index=["kind", "strength"], columns="signal", values="regret").round(3)
    text = (
        "## P3c clean-data agreement by setup\n\n"
        + clean.to_markdown()
        + "\n\n## P3c Kendall [95% CI] by bias\n\n"
        + table[list(LABELS)].to_markdown()
        + "\n\n## P3c regret of the picked model (PEHE / best - 1)\n\n"
        + regret[list(LABELS)].to_markdown()
        + "\n"
    )
    Path("outputs/p3c_report.md").write_text(text)
    summ.to_json("outputs/p3c_summary.json", orient="records")
    print(text)


if __name__ == "__main__":
    main()
