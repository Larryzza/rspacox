#!/usr/bin/env python3
"""Does censoring depend on X? Cox model for the censoring time in the analysis pool (Section 4).

    python nhanes/censoring.py

For Analyses A and B, fits the Cox model for the censoring time given X that gives the censoring
weights (Breslow ties; a censoring strictly before tau = 10 years is the event, a death or follow-up
to tau censors the censoring time), and writes ``results/nhanes/censoring.csv`` with the hazard
ratios of censoring per standard deviation and their 95% confidence intervals, and prints the
likelihood ratio test of no dependence.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

from rspacox._censoring import fit_censoring

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import RESULTS, TAU, load  # noqa: E402


def diagnostic(analysis: str) -> tuple[pd.DataFrame, float, int]:
    d = load(analysis)
    X, time, event = d["X"], d["time"], d["event"]
    fit = fit_censoring(X, time, event, TAU)
    K = fit.at_risk.shape[1]
    count = np.bincount(fit.group[fit.censored], minlength=K + 1)[:K]

    def log_pl(g):
        eta = X @ g
        top = eta.max()
        return eta[fit.censored].sum() - count @ (np.log((fit.at_risk * np.exp(eta - top)[:, None]).sum(0)) + top)

    lr = 2.0 * (log_pl(fit.gamma) - log_pl(np.zeros(X.shape[1])))
    se = np.sqrt(np.diag(np.linalg.inv(fit.information * len(X))))
    table = pd.DataFrame({"analysis": analysis, "coefficient": d["names"], "hazard_ratio": np.exp(fit.gamma),
                          "lower": np.exp(fit.gamma - 1.959964 * se), "upper": np.exp(fit.gamma + 1.959964 * se)})
    return table, float(lr), X.shape[1]


def main() -> int:
    tables = []
    for analysis in ("A", "B"):
        table, lr, df = diagnostic(analysis)
        tables.append(table)
        print(f"analysis {analysis}: likelihood ratio {lr:.1f} on {df} df, p = {stats.chi2.sf(lr, df):.2g}")
        print(table.drop(columns="analysis").to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.concat(tables).to_csv(RESULTS / "censoring.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
