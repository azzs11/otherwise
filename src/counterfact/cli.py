"""Command-line interface.

counterfact validate preds.csv --treatment t --outcome y [--propensity 0.85]
                     [--models tau_a,tau_b] [--features f0,f1,...] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from counterfact.report import validate_models


def _cols(arg: str | None) -> list[str]:
    return [c.strip() for c in arg.split(",") if c.strip()] if arg else []


def cmd_validate(a: argparse.Namespace) -> int:
    df = pl.read_csv(a.csv) if not str(a.csv).endswith(".parquet") else pl.read_parquet(a.csv)
    missing = [
        c for c in [a.treatment, a.outcome, *_cols(a.models), *_cols(a.features)] if c not in df.columns
    ]
    if missing:
        print(f"error: columns not found: {', '.join(missing)}", file=sys.stderr)
        return 2
    features = _cols(a.features)
    models = _cols(a.models) or [
        c for c in df.columns if c not in (a.treatment, a.outcome, *features) and df[c].dtype.is_numeric()
    ]
    if not models:
        print("error: no prediction columns found; pass --models", file=sys.stderr)
        return 2
    rep = validate_models(
        {m: df[m].to_numpy().astype(float) for m in models},
        df[a.treatment].to_numpy(),
        df[a.outcome].to_numpy(),
        propensity=a.propensity,
        X=df.select(features).to_numpy().astype(float) if features else None,
        n_boot=a.n_boot,
        seed=a.seed,
    )
    print(rep.to_text())
    if a.json:
        Path(a.json).write_text(json.dumps(rep.to_dict(), indent=2, default=float))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="counterfact", description="Deep uplift models and their validation.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="rank uplift models on your data with confidence intervals")
    v.add_argument("csv", type=Path, help="CSV or parquet with treatment, outcome and one column per model")
    v.add_argument("--treatment", required=True, help="0/1 treatment column")
    v.add_argument("--outcome", required=True, help="outcome column")
    v.add_argument(
        "--models", help="comma-separated prediction columns (default: every other numeric column)"
    )
    v.add_argument(
        "--features", help="comma-separated feature columns, to check randomisation / correct selection"
    )
    v.add_argument("--propensity", type=float, help="P(treated) if the data is a randomised trial")
    v.add_argument("--n-boot", type=int, default=200)
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--json", help="also write the report as JSON")
    v.set_defaults(fn=cmd_validate)
    a = ap.parse_args(argv)
    np.seterr(all="ignore")
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
