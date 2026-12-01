#!/usr/bin/env python3
"""Summaries and tables of the simulations.

    python simulation/summarize.py [--results DIR]

Reads ``results/simulation/<setting>_n<n>.csv`` and ``references_<setting>.json`` and writes,
in ``results/simulation/summary/``:

- ``targets.csv``, ``table1.tex``: partial-likelihood limits and beta_tau^* (Table 1);
- ``metrics.csv``: for every method group, setting, n, m, censoring level, coefficient and
  method, the number of replicates, mean estimate, bias over the empirical standard deviation,
  mean squared error around beta_tau^* and its ratio to that of the labelled-only estimator,
  coverage of beta_tau^*, and mean estimated standard error over the empirical standard
  deviation;
- ``table_s1.tex``, ``table_s2.tex``, ``table_s3.tex``: mean squared error ratios of SRPP-Cox
  in Settings 1-3, 4 and 5 (Tables S1-S3);
- ``root_vs_onestep.csv``: root and one-step solutions compared on the same replicates
  (Section S7), with the root's failures in ``root_failures.csv``.

Method groups: ``srpp`` (labelled-only and SRPP-Cox, one-step, on the replicates where every
method of the group converged) gives the figures and Tables S1-S3; ``root`` the root
solutions, each method on the replicates where it converged.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from design import CRITICAL_95  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results" / "simulation"
SETTINGS = ("s1", "s2", "s3", "s4", "s5")
RULES = ("rule1", "rule2", "joint")
SRPP = ("labelled", *(f"srpp_{r}" for r in RULES))
ROOT = ("labelled", *(f"srpp_root_{r}" for r in RULES))
CELL = ["setting", "n", "m", "censoring", "coefficient"]


def load(directory: Path = RESULTS) -> tuple[pd.DataFrame, dict]:
    frames, refs = [], {}
    for setting in SETTINGS:
        path = directory / f"references_{setting}.json"
        if path.exists():
            refs[setting] = json.loads(path.read_text())
        for n in (200, 500):
            f = directory / f"{setting}_n{n}.csv"
            if f.exists():
                frames.append(pd.read_csv(f).assign(setting=setting))
    if not frames:
        raise SystemExit(f"no results in {directory}")
    data = pd.concat(frames, ignore_index=True)
    key = ["setting", "replicate", "n", "m", "censoring", "method", "coefficient"]
    data = data.drop_duplicates(key, keep="last")
    data["message"] = data["message"].fillna("")
    index = data.coefficient.map({"X1": 0, "X2": 1})
    data["star"] = [refs[s]["beta_tau_star"][j] for s, j in zip(data.setting, index)]
    return data, refs


def metrics(data: pd.DataFrame, group: str, names: tuple[str, ...], intersect: bool) -> pd.DataFrame:
    rows = data[data.method.isin(names)]
    ok = rows[rows.message == ""]
    if intersect:
        complete = ok.groupby(CELL + ["replicate"]).method.nunique()
        complete = complete[complete == len(names)].reset_index()[CELL + ["replicate"]]
        ok = ok.merge(complete, on=CELL + ["replicate"])
    out = []
    for key, g in ok.groupby(CELL + ["method"]):
        b, se = g.estimate.to_numpy(), g.se.to_numpy()
        star = g.star.iloc[0]
        sd = b.std(ddof=1)
        out.append({**dict(zip(CELL + ["method"], key)), "group": group, "replicates": len(g),
                    "mean": b.mean(), "beta_tau_star": star, "bias_over_sd": (b.mean() - star) / sd,
                    "empirical_sd": sd, "mse": np.mean((b - star) ** 2),
                    "coverage": np.mean(np.abs(b - star) <= CRITICAL_95 * se),
                    "se_over_sd": se.mean() / sd})
    out = pd.DataFrame(out)
    if out.empty or not (out.method == "labelled").any():
        return pd.DataFrame()
    labelled = out[out.method == "labelled"].set_index(CELL).mse
    out["mse_ratio"] = [labelled[tuple(r[c] for c in CELL)] / r["mse"] for _, r in out.iterrows()]
    failures = (rows[rows.message != ""].groupby(CELL + ["method"]).replicate.nunique()
                .rename("failed").reset_index())
    return out.merge(failures, on=CELL + ["method"], how="left").fillna({"failed": 0})


def all_metrics(data: pd.DataFrame) -> pd.DataFrame:
    parts = [metrics(data, "srpp", SRPP, True), metrics(data, "root", ROOT, False)]
    return pd.concat([p for p in parts if len(p)], ignore_index=True)


# ---------------------------------------------------------------------------- tables

def targets(refs: dict) -> pd.DataFrame:
    rows = []
    for setting, r in refs.items():
        for j, coefficient in enumerate(("X1", "X2")):
            rows.append({"setting": setting, "coefficient": coefficient, "tau": r["tau"],
                         **{f"pl_{int(float(c) * 100)}": v[j] for c, v in r["pl_limit"].items()},
                         "beta_tau_star": r["beta_tau_star"][j]})
    return pd.DataFrame(rows)


def _num(x: float) -> str:
    return f"${x:.2f}$".replace("$-", "$-")


def table1(t: pd.DataFrame) -> str:
    lines = []
    for k, setting in enumerate(("s1", "s2", "s3"), start=1):
        for coefficient in ("X1", "X2"):
            r = t[(t.setting == setting) & (t.coefficient == coefficient)].iloc[0]
            lead = f"{k} & " if coefficient == "X1" else "& "
            cells = " & ".join(_num(r[c]) for c in ("pl_0", "pl_25", "pl_50", "beta_tau_star"))
            lines.append(f"{lead}$X_{coefficient[1]}$ & {cells} \\\\")
    return "\n".join(lines) + "\n"


def mse_table(m: pd.DataFrame, settings: tuple[str, ...]) -> str:
    srpp = m[m.group == "srpp"]
    columns = [(c, n, u) for c in (0.25, 0.5) for n in (200, 500) for u in (1000, 3000)]
    lines = []
    for k, setting in enumerate(settings):
        if k:
            lines.append("\\midrule")
        for rule, label in zip(RULES, ("1", "2", "Joint")):
            for coefficient in ("X1", "X2"):
                cells = []
                for c, n, u in columns:
                    hit = srpp[(srpp.setting == setting) & (srpp.method == f"srpp_{rule}")
                               & (srpp.coefficient == coefficient) & (srpp.n == n) & (srpp.m == u)
                               & np.isclose(srpp.censoring, c)]
                    cells.append(f"{hit.mse_ratio.iloc[0]:.2f}" if len(hit) else "--")
                lead = []
                if len(settings) > 1:
                    lead.append(setting[1] if rule == "rule1" and coefficient == "X1" else "")
                lead.append(label if coefficient == "X1" else "")
                lines.append(" & ".join(lead + [f"$X_{coefficient[1]}$"] + cells) + " \\\\")
    return "\n".join(lines) + "\n"


def root_vs_onestep(data: pd.DataFrame, m: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = ["setting", "replicate", "n", "m", "censoring", "coefficient"]
    rows = []
    for rule in RULES:
        one = data[data.method == f"srpp_{rule}"]
        root = data[(data.method == f"srpp_root_{rule}") & (data.message == "")]
        both = root.merge(one, on=keys, suffixes=("_root", "_one"))
        both["z"] = (both.estimate_root - both.estimate_one).abs() / both.se_one
        z = both.groupby(CELL).z.agg(z_median="median", z_max="max",
                                     n_above_1=lambda v: int((v > 1).sum())).reset_index()
        r1 = m[(m.group == "srpp") & (m.method == f"srpp_{rule}")]
        rr = m[(m.group == "root") & (m.method == f"srpp_root_{rule}")]
        t = r1[CELL + ["mse_ratio", "coverage"]].merge(
            rr[CELL + ["mse_ratio", "coverage", "failed", "replicates"]], on=CELL,
            suffixes=("_onestep", "_root"))
        rows.append(t.merge(z, on=CELL).assign(rule=rule))
    failures = (data[data.method.str.startswith("srpp_root") & (data.message != "")]
                .groupby(["setting", "n", "method", "message"]).size().rename("count").reset_index())
    return pd.concat(rows, ignore_index=True), failures


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args(argv)
    data, refs = load(args.results)
    out = args.results / "summary"
    out.mkdir(parents=True, exist_ok=True)
    t = targets(refs)
    t.to_csv(out / "targets.csv", index=False)
    if all(s in refs for s in ("s1", "s2", "s3")):
        (out / "table1.tex").write_text(table1(t))
    m = all_metrics(data)
    m.to_csv(out / "metrics.csv", index=False)
    for name, settings in (("table_s1", ("s1", "s2", "s3")), ("table_s2", ("s4",)),
                           ("table_s3", ("s5",))):
        (out / f"{name}.tex").write_text(mse_table(m, settings))
    if (data.method.str.startswith("srpp_root")).any():
        comparison, failures = root_vs_onestep(data, m)
        comparison.to_csv(out / "root_vs_onestep.csv", index=False)
        failures.to_csv(out / "root_failures.csv", index=False)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
