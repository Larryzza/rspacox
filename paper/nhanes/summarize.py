#!/usr/bin/env python3
"""Summaries of the NHANES analysis (Table 2).

    python nhanes/summarize.py [--results DIR]

Reads ``results/nhanes/fits_A.csv`` and ``fits_B.csv`` (censoring weights from a Cox model given X,
the paper's analysis) and, when present, ``fits_A_km.csv`` and ``fits_B_km.csv`` (reverse
Kaplan-Meier weights), and writes, in ``results/nhanes/``:

- ``metrics.csv``: for every analysis, method and coefficient, the number of splits, the full-pool
  reference estimate, the mean estimate, the bias over the empirical standard deviation, the mean
  squared error around the reference and its ratio to that of the labelled-only estimator
  (MSE_L / MSE), and the mean estimated standard error over the empirical standard deviation;
- ``table2.tex``: the median and range over the coefficients of the mean squared error ratio
  (Table 2);
- ``metrics_km.csv`` and ``table_km.tex``: the same with Kaplan-Meier weights, and the table of the
  Supplementary Material that sets the two weights side by side.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results" / "nhanes"
METHODS = {"luna": "Luna", "nano": "nano", "luna_nano": "Luna $+$ nano",
           "followup": "Without LLM: observed follow-up time",
           "luna_outcome": "With LLM: Luna given the observed outcome"}
HEADINGS = {"A": "Analysis A, less informative predictions", "B": "Analysis B, more informative predictions"}


def metrics(fits: pd.DataFrame) -> pd.DataFrame:
    reference = fits[fits.method == "full_pool"].set_index("coefficient").estimate
    splits = fits[fits.split >= 0]
    failed = splits[splits.message.notna()].split.unique()
    ok = splits[~splits.split.isin(failed)]
    out = []
    for (method, coefficient), g in ok.groupby(["method", "coefficient"], sort=False):
        b, ref = g.estimate.to_numpy(), reference[coefficient]
        sd = b.std(ddof=1)
        out.append({"method": method, "coefficient": coefficient, "splits": len(g), "reference": ref,
                    "mean": b.mean(), "bias_over_sd": (b.mean() - ref) / sd, "empirical_sd": sd,
                    "mse": np.mean((b - ref) ** 2), "se_over_sd": g.se.mean() / sd})
    out = pd.DataFrame(out)
    labelled = out[out.method == "labelled"].set_index("coefficient").mse
    out["mse_ratio"] = labelled[out.coefficient].to_numpy() / out.mse
    return out


def _cell(m: pd.DataFrame, analysis: str, method: str) -> str:
    r = m[(m.analysis == analysis) & (m.method == method)].mse_ratio
    return f"${r.median():.3f}$ (${r.min():.3f}$--${r.max():.3f}$)"


KM_LABELS = {"luna": "Luna", "nano": "nano", "luna_nano": "Luna $+$ nano",
             "followup": "Observed follow-up time", "luna_outcome": "Luna given the observed outcome"}


def table_km(cox: pd.DataFrame, km: pd.DataFrame) -> str:
    lines = []
    for analysis in HEADINGS:
        if lines:
            lines.append("\\addlinespace")
        lines.append(f"\\multicolumn{{3}}{{@{{}}l}}{{\\emph{{Analysis {analysis}}}}} \\\\")
        for method, label in KM_LABELS.items():
            lines.append(f"\\quad {label} & {_cell(cox, analysis, method)} & {_cell(km, analysis, method)} \\\\")
    return "\n".join(lines) + "\n"


def table2(m: pd.DataFrame) -> str:
    lines = []
    for analysis, heading in HEADINGS.items():
        if lines:
            lines.append("\\addlinespace")
        lines.append(f"\\multicolumn{{2}}{{@{{}}l}}{{\\emph{{{heading}}}}} \\\\")
        for method, label in METHODS.items():
            r = m[(m.analysis == analysis) & (m.method == method)].mse_ratio
            lines.append(f"\\quad {label} & ${r.median():.3f}$ (${r.min():.3f}$--${r.max():.3f}$) \\\\")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args(argv)
    def all_metrics(suffix: str) -> pd.DataFrame:
        parts = [metrics(pd.read_csv(args.results / f"fits_{a}{suffix}.csv")).assign(analysis=a) for a in HEADINGS]
        m = pd.concat(parts, ignore_index=True)
        return m[["analysis", *m.columns[:-1]]]

    m = all_metrics("")
    m.to_csv(args.results / "metrics.csv", index=False)
    (args.results / "table2.tex").write_text(table2(m))
    if all((args.results / f"fits_{a}_km.csv").exists() for a in HEADINGS):
        km = all_metrics("_km")
        km.to_csv(args.results / "metrics_km.csv", index=False)
        (args.results / "table_km.tex").write_text(table_km(m, km))
    for a in HEADINGS:
        s = m[m.analysis == a]
        print(f"analysis {a}: {s.splits.min()} splits, max |bias| / sd {s.bias_over_sd.abs().max():.3f}")
    print(f"wrote {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
