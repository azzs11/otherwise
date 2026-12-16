"""Figures: Qini curves and policy-value-vs-budget curves."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

from counterfact.metrics import Curve  # noqa: E402
from counterfact.policy import BudgetCurve  # noqa: E402

sns.set_theme(style="whitegrid", context="notebook")


def plot_qini(curves: dict[str, Curve], path: Path, title: str = "Qini curves") -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    end = None
    for name, c in curves.items():
        ax.plot(c.fraction, c.value, label=name, lw=1.6)
        end = c.value[-1]
    if end is not None:
        ax.plot([0, 1], [0, end], "k--", lw=1, label="random")
    ax.set(xlabel="share of population targeted", ylabel="incremental outcomes / N", title=title)
    ax.legend(frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_budget(curves: dict[str, BudgetCurve], path: Path, title: str = "Policy value vs budget") -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for name, c in curves.items():
        ax.plot(c.fraction, c.value, marker="o", ms=3, lw=1.4, label=name)
    ax.set(xlabel="share of population treated", ylabel="estimated mean outcome (IPW)", title=title)
    ax.legend(frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
