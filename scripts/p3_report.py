"""Summarise P3a / P3b results into tables (stdout + markdown) and figures.

uv run python scripts/p3_report.py outputs/p3a_signals_n300000.json outputs/p3b_bias_n200000_s*.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

sns.set_theme(style="whitegrid", context="notebook")
FIG = Path("outputs/figures")


def report_p3a(path: Path) -> str:
    d = json.loads(path.read_text())
    ag = pd.DataFrame(d["agreement"])
    tab = ag.groupby(["truth", "signal"])[["kendall", "regret"]].mean().unstack(0).round(3)
    real = pd.DataFrame(d["real"]).set_index("model")
    picks = {
        "qini": real["qini"].idxmax(),
        "auuc": real["auuc"].idxmax(),
        "tau_risk": real["tau_risk"].idxmin(),
        "blp_het_dist": real["blp_het_dist"].idxmin(),
        "gates_err": real["gates_err"].idxmin(),
    }
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(ag, x="signal", y="kendall", hue="truth", ax=ax, errorbar="sd")
    ax.set(title="Does the observable signal rank models like the truth?", ylabel="Kendall tau", xlabel="")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "p3a_signal_agreement.png", dpi=150)
    plt.close(fig)
    out = "## P3a: signal agreement with truth (mean over scenarios x seeds)\n\n" + tab.to_markdown() + "\n\n"
    out += "Real Criteo, model picked by each signal:\n\n" + "\n".join(
        f"- {k}: {v}" for k, v in picks.items()
    )
    out += "\n\nReal Criteo signals:\n\n" + real.round(5).to_markdown() + "\n"
    return out


def report_p3b(paths: list[Path]) -> str:
    ds = [json.loads(p.read_text()) for p in paths]
    d = ds[0]
    rows = pd.concat([pd.DataFrame(x["rows"]) for x in ds], ignore_index=True)
    ranks = pd.concat([pd.DataFrame(x["ranks"]) for x in ds], ignore_index=True)
    rows["qini_drift"] = rows.qini_biased - rows.qini_clean
    kinds = list(d["strengths"])

    fig, axes = plt.subplots(2, len(kinds), figsize=(4 * len(kinds), 7), sharey="row")
    for j, kind in enumerate(kinds):
        r = rows[rows.kind == kind]
        sns.lineplot(r, x="strength", y="pehe", hue="model", marker="o", ax=axes[0, j], legend=j == 0)
        axes[0, j].set(title=kind, ylabel="true PEHE (clean test)" if j == 0 else "")
        k = ranks[(ranks.kind == kind) & (ranks.truth == "pehe")]
        sns.lineplot(k, x="strength", y="kendall", marker="o", ax=axes[1, j], color="k")
        axes[1, j].axhline(0, color="grey", lw=0.8)
        axes[1, j].set(ylabel="Kendall(biased Qini, -PEHE)" if j == 0 else "", ylim=(-1.05, 1.05))
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "p3b_bias_stress.png", dpi=150)
    plt.close(fig)

    pe = rows.pivot_table(index=["kind", "strength"], columns="model", values="pehe").round(4)
    dr = rows.pivot_table(index=["kind", "strength"], columns="model", values="qini_drift").round(4)
    kd = ranks.pivot_table(index=["kind", "strength"], columns="truth", values="kendall").round(2)
    return (
        "## P3b: true PEHE under bias\n\n"
        + pe.to_markdown()
        + "\n\n## P3b: Qini drift (biased test - clean test)\n\n"
        + dr.to_markdown()
        + "\n\n## P3b: Kendall(biased-test Qini ranking, truth ranking)\n\n"
        + kd.to_markdown()
        + "\n"
    )


def main() -> None:
    paths = [Path(a) for a in sys.argv[1:]]
    parts = [report_p3a(p) for p in paths if "p3a_signals" in p.name]
    p3b = [p for p in paths if "p3b" in p.name]
    if p3b:
        parts.append(f"(P3b merged from {len(p3b)} file(s))\n\n" + report_p3b(p3b))
    text = "\n".join(parts)
    print(text)
    Path("outputs/p3_report.md").write_text(text)


if __name__ == "__main__":
    main()
