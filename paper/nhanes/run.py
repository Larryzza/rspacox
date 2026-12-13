#!/usr/bin/env python3
"""Repeated splits of the NHANES analysis pool (Section 4).

    python nhanes/run.py --analysis A --splits 500 --workers 8 [--censoring km] [--solver root]

Analysis A has age in X, Analysis B only in Z. X holds the five risk factors (and age in
Analysis A), each winsorized at its 0.5th and 99.5th percentiles in the pool and standardized,
and the indicator of female sex. The target is the IPCW Cox score truncated at tau = 10 years, with
censoring weights from a Cox model for the censoring time given X (``--censoring cox``, the paper's
analysis) or from the reverse Kaplan-Meier estimator (``--censoring km``, the comparison table of the
Supplementary Material).

Each split labels a random 20% of the pool and masks the outcomes of the rest, the unlabelled
sample. Estimators: ``labelled`` (labelled-only), RSPA-Cox with ``luna``, ``nano`` and
``luna_nano`` (both), and the outcome-informed rules ``followup`` (the observed follow-up time) and
``luna_outcome`` (Luna given the observed outcome). RSPA-Cox is the one-step estimator (``--solver
one_step``, the paper's analysis) or the root of the estimating equation (``--solver root``, compared
with the one-step estimator in Section S8). The splits are numbered 0-499; split -1 is ``full_pool``,
the labelled-only estimator on the whole pool, the reference.

Writes ``results/nhanes/fits_<analysis>.csv``, with ``_km`` added for ``--censoring km`` and ``_root``
for ``--solver root`` (``fits_A_root.csv``, ``fits_A_km_root.csv``), one row per split, method and
coefficient. An interrupted run resumes from the last complete split.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import rspacox
from rspacox import _core

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cohort import OUTPUT as COHORT, RISK_FACTORS  # noqa: E402

HERE = Path(__file__).resolve().parent
PREDICTIONS = HERE / "predictions"
RESULTS = HERE.parent / "results" / "nhanes"
TAU = 10.0
LABELLED_SHARE = 0.2
SEED = 20261104
HORIZONS = np.array([2.0, 4.0, 6.0, 8.0, 12.0])
P_RANGE = (1e-4, 1 - 1e-4)
BEYOND = 100.0
WINSOR = (0.005, 0.995)
RULES = {"luna": (0,), "nano": (1,), "luna_nano": (0, 1), "followup": (2,), "luna_outcome": (3,)}
FIELDS = ("analysis", "split", "method", "coefficient", "estimate", "se", "message")


# ---------------------------------------------------------------------------- auxiliary event times

def _log_survival(p: np.ndarray) -> np.ndarray:
    """log S at 0 and at the horizons: probabilities clipped, running minimum of log S."""

    log_s = np.minimum.accumulate(np.log1p(-np.clip(p, *P_RANGE)), axis=1)
    return np.hstack([np.zeros((len(p), 1)), log_s])


def auxiliary_times(p: np.ndarray, tau: float = TAU) -> np.ndarray:
    """Auxiliary event times from death probabilities at HORIZONS (Section S11).

    The threshold c is the midpoint between successive distinct probabilities at tau for which the
    share of probabilities above c is closest to their mean; the time is when the curve, linear in
    log S between the horizons, reaches 1 - c, or beyond the last horizon the time of the constant
    hazard implied by S at that horizon, capped at BEYOND.
    """

    knots = np.concatenate(([0.0], HORIZONS))
    log_s = _log_survival(p)
    k = int(np.searchsorted(knots, tau))
    w = (tau - knots[k - 1]) / (knots[k] - knots[k - 1])
    p_tau = -np.expm1((1 - w) * log_s[:, k - 1] + w * log_s[:, k])
    clipped = np.clip(p_tau, *P_RANGE)
    distinct = np.unique(clipped)
    cuts = (distinct[:-1] + distinct[1:]) / 2
    above = (clipped[:, None] > cuts[None, :]).mean(axis=0)
    target = np.log(1.0 - cuts[np.argmin(np.abs(above - p_tau.mean()))])
    crossed = log_s <= target
    j = np.maximum(np.argmax(crossed, axis=1), 1)
    rows = np.arange(len(log_s))
    upper, lower = log_s[rows, j - 1], log_s[rows, j]
    within = knots[j - 1] + (upper - target) / np.where(crossed.any(axis=1), upper - lower, 1.0) * (
        knots[j] - knots[j - 1])
    beyond = np.minimum(knots[-1] * target / log_s[:, -1], BEYOND)
    return np.where(crossed.any(axis=1), within, beyond)


# ---------------------------------------------------------------------------- data

def load(analysis: str) -> dict:
    pool = pd.read_csv(COHORT).sort_values(["female", "SEQN"]).reset_index(drop=True)
    x = [*RISK_FACTORS, "age"] if analysis == "A" else list(RISK_FACTORS)
    columns = []
    for name in x:
        low, high = pool[name].quantile(WINSOR)
        clipped = pool[name].clip(low, high)
        columns.append((clipped - clipped.mean()) / clipped.std())
    X = np.column_stack([*columns, pool["female"].to_numpy(float)])
    time = pool["followup_years"].to_numpy(float)
    time = np.where(time > 0, time, 1.0 / 24.0)
    probabilities = {}
    for name in ("luna", "nano", "luna_outcome"):
        p = pool[["SEQN"]].merge(pd.read_csv(PREDICTIONS / f"{name}.csv"), on="SEQN", how="left",
                                 validate="one_to_one")
        probabilities[name] = p[[f"p_death_{int(h)}y" for h in HORIZONS]].to_numpy(float)
        if np.isnan(probabilities[name]).any():
            raise ValueError(f"{name}: participants without predictions")
    pred = np.column_stack([auxiliary_times(probabilities["luna"]), auxiliary_times(probabilities["nano"]),
                            time, auxiliary_times(probabilities["luna_outcome"])])
    return {"X": X, "time": time, "event": pool["death"].to_numpy() == 1, "pred": pred,
            "names": [*x, "female"]}


# ---------------------------------------------------------------------------- fits

_DATA: dict = {}


def _init(analysis: str, censoring: str, solver: str = "one_step") -> None:
    _DATA.update(load(analysis), analysis=analysis, censoring=censoring, solver=solver)


def _data(*args) -> _core.Data:
    return _core.Data(*args, TAU, _DATA["censoring"])


def _labelled(d: _core.Data):
    fit = _core.fit_supervised(d)
    if not fit.converged:
        raise RuntimeError(fit.message)
    return fit.beta, np.sqrt(np.diag(_core.supervised_vcov(d, fit.beta)))


def _rspa(d: _core.Data):
    fit = rspacox.rspacox(d.X, d.time, d.event.astype(int), d.pred, d.X_u, d.pred_u, tau=TAU,
                          censoring=d.censoring, solver=_DATA["solver"])
    if not fit.converged:
        raise RuntimeError(fit.message)
    return fit.coef, fit.se


def _rows(split: int, method: str, function, d: _core.Data) -> list[dict]:
    try:
        estimate, se = function(d)
        message = ""
    except Exception as exc:  # recorded; the summary drops splits with a failed fit
        p = d.X.shape[1]
        estimate, se, message = np.full(p, np.nan), np.full(p, np.nan), f"{type(exc).__name__}: {exc}"[:200]
    return [{"analysis": _DATA["analysis"], "split": split, "method": method, "coefficient": name,
             "estimate": repr(float(b)), "se": repr(float(s)), "message": message}
            for name, b, s in zip(_DATA["names"], estimate, se)]


def run_split(split: int) -> list[dict]:
    X, time, event, pred = _DATA["X"], _DATA["time"], _DATA["event"], _DATA["pred"]
    n = len(X)
    if split == -1:
        return _rows(-1, "full_pool", _labelled, _data(X, time, event, pred[:, :1], X[:0], pred[:0, :1]))
    order = np.random.default_rng([SEED, 0, split]).permutation(n)
    n_lab = int(round(LABELLED_SHARE * n))
    lab, unl = np.sort(order[:n_lab]), np.sort(order[n_lab:])
    rows = []
    for method, columns in (("labelled", None), *RULES.items()):
        c = list(columns or (0,))
        d = _data(X[lab], time[lab], event[lab], pred[np.ix_(lab, c)], X[unl], pred[np.ix_(unl, c)])
        rows += _rows(split, method, _labelled if columns is None else _rspa, d)
    return rows


def _done(path: Path, p: int) -> set[int]:
    if not path.exists():
        return set()
    counts = pd.read_csv(path, usecols=["split"]).split.value_counts()
    return {int(s) for s, k in counts.items() if k == (p if s == -1 else p * (1 + len(RULES)))}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--analysis", choices=("A", "B"), required=True)
    parser.add_argument("--splits", type=int, default=500)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    parser.add_argument("--censoring", choices=("cox", "km"), default="cox",
                        help="censoring weights: Cox model given X (default, the paper) or Kaplan-Meier")
    parser.add_argument("--solver", choices=("one_step", "root"), default="one_step",
                        help="RSPA-Cox by one Newton step (default, the paper) or the root of the equation")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = ("_km" if args.censoring == "km" else "") + ("_root" if args.solver == "root" else "")
    path = args.output_dir / f"fits_{args.analysis}{suffix}.csv"
    done = _done(path, len(RISK_FACTORS) + (2 if args.analysis == "A" else 1))
    todo = [s for s in range(-1, args.splits) if s not in done]
    print(f"[analysis {args.analysis}, {args.censoring} weights, {args.solver}] {len(todo)} splits to run "
          "(and the full pool)",
          flush=True)
    new = not path.exists()
    with path.open("a", newline="") as handle, ProcessPoolExecutor(
            args.workers, initializer=_init, initargs=(args.analysis, args.censoring, args.solver)) as pool:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        for k, rows in enumerate(pool.map(run_split, todo), start=1):
            writer.writerows(rows)
            handle.flush()
            if k % 25 == 0 or k == len(todo):
                print(f"[analysis {args.analysis}] {k}/{len(todo)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
