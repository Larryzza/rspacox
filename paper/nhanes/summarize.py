#!/usr/bin/env python3
"""Summaries of the NHANES analysis (Table 1).

    python nhanes/summarize.py [--results DIR]

Reads ``results/nhanes/fits.csv`` (one-step estimator, the paper's analysis) and, when present,
``fits_root.csv`` (root of the estimating equation), and writes, in ``results/nhanes/``:

- ``metrics.csv``: for every method and coefficient, the number of splits, the full-pool reference
  estimate, the mean estimate, the bias over the empirical standard deviation, the mean squared error
  around the reference and its ratio to that of the labelled-only estimator (MSE_L / MSE), and the
  mean estimated standard error over the empirical standard deviation;
- ``table1.tex``: the median and range over the coefficients of the mean squared error ratio
  (Table 1);
- ``metrics_root.csv`` and ``root_vs_onestep.csv``: the metrics with the root of the estimating
  equation, and, for every rule and coefficient, the root and one-step estimators compared on the same
  splits (Section S7): mean squared error ratios, the median and maximum over the splits of
  |root - one-step| / (standard error of the one-step estimator), and the number of splits where the
  root was not found.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results" / "nhanes"
SIGMAS = (10, 5, 1)
TABLE1 = (("Predictions based on participant characteristics",
           (("Luna", "luna"), ("gpt-4.1-nano", "nano"), ("Joint", "luna_nano"))),
          ("Luna with additional auxiliary information",
           tuple((f"$\\sigma={s}$", f"luna_s{s}") for s in SIGMAS)),
          ("Luna with additional auxiliary information, jointly with Luna and gpt-4.1-nano",
           tuple((f"$\\sigma={s}$", f"joint_s{s}") for s in SIGMAS)))
RULES = tuple(method for _, rows in TABLE1 for _, method in rows)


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


def root_vs_onestep(one: pd.DataFrame, root: pd.DataFrame, m: pd.DataFrame,
                    m_root: pd.DataFrame) -> pd.DataFrame:
    keys = ["split", "method", "coefficient"]
    a = one[one.method.isin(RULES) & (one.split >= 0)]
    b = root[root.method.isin(RULES) & (root.split >= 0)]
    failed = b[b.message.notna()].groupby("method").split.nunique()
    both = b[b.message.isna()].merge(a, on=keys, suffixes=("_root", "_one"))
    both["z"] = (both.estimate_root - both.estimate_one).abs() / both.se_one
    z = both.groupby(["method", "coefficient"], sort=False).z.agg(z_median="median", z_max="max").reset_index()
    ratios = m[["method", "coefficient", "mse_ratio"]].merge(
        m_root[["method", "coefficient", "mse_ratio"]], on=["method", "coefficient"],
        suffixes=("_onestep", "_root"))
    out = ratios[ratios.method.isin(RULES)].merge(z, on=["method", "coefficient"])
    out["root_failed"] = failed.reindex(out.method).fillna(0).astype(int).to_numpy()
    return out


def table1(m: pd.DataFrame) -> str:
    lines = []
    for heading, rows in TABLE1:
        if lines:
            lines.append("\\addlinespace")
        lines.append(f"\\multicolumn{{2}}{{@{{}}l}}{{\\textit{{{heading}}}}} \\\\")
        for label, method in rows:
            r = m[m.method == method].mse_ratio
            lines.append(f"\\quad {label}\n& {r.median():.2f} ({r.min():.2f}--{r.max():.2f}) \\\\")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args(argv)
    one = pd.read_csv(args.results / "fits.csv")
    m = metrics(one)
    m.to_csv(args.results / "metrics.csv", index=False)
    (args.results / "table1.tex").write_text(table1(m))
    print(f"{m.splits.min()} splits, max |bias| / sd {m.bias_over_sd.abs().max():.3f}")
    if (args.results / "fits_root.csv").exists():
        root = pd.read_csv(args.results / "fits_root.csv")
        m_root = metrics(root)
        m_root.to_csv(args.results / "metrics_root.csv", index=False)
        comparison = root_vs_onestep(one, root, m, m_root)
        comparison.to_csv(args.results / "root_vs_onestep.csv", index=False)
        print(f"root vs one-step: max |root - one-step| / se {comparison.z_max.max():.3g}, "
              f"largest change in MSE ratio "
              f"{(comparison.mse_ratio_root - comparison.mse_ratio_onestep).abs().max():.3g}, "
              f"splits without a root {comparison.root_failed.max()}")
    print(f"wrote {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
