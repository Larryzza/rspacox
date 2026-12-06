#!/usr/bin/env python3
"""Run the simulation for one setting and one labelled sample size.

    python simulation/run.py --setting s1 --n 500 --replicates 2000 --workers 8

Writes ``results/simulation/<setting>_n<n>.csv`` (one row per replicate, unlabelled size,
censoring level, method and coefficient) and, once per setting,
``results/simulation/references_<setting>.json`` (tau, beta_tau^*, the censoring hazards and
the partial-likelihood limits). An interrupted run resumes from the last complete
replicate. ``--methods`` restricts the run to some of the methods in ``methods.METHODS``.
``--surrogate-sd s1,s2`` replaces the noise SDs of Z1 and Z2 in Settings 1 and 2 (use it with
``--output-dir``; the reference values do not depend on Z).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import dataclasses
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design  # noqa: E402
import methods  # noqa: E402
from srppcox import _core  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results" / "simulation"
FIELDS = ("replicate", "n", "m", "censoring", "method", "coefficient", "estimate", "se", "message")
LABELLED_ONLY = ("labelled",)


def references(setting: str, directory: Path = RESULTS) -> dict:
    path = directory / f"references_{setting}.json"
    default = RESULTS / path.name
    if not path.exists() and default.exists():
        directory.mkdir(parents=True, exist_ok=True)
        path.write_text(default.read_text())
    if not path.exists():
        print(f"[{setting}] computing reference values (10^6 subjects, 4 repeats)", flush=True)
        directory.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(design.references(design.SETTINGS[setting]), indent=1) + "\n")
    return json.loads(path.read_text())


_STATE: dict = {}


def _init(setting: str, refs: dict, method_names: list[str], surrogate_sd=None) -> None:
    dgp = design.SETTINGS[setting]
    if surrogate_sd is not None:
        dgp = dataclasses.replace(dgp, surrogate_sd=tuple(surrogate_sd))
    _STATE.update(dgp=dgp, rules=design.train_rules(dgp), refs=refs, methods=method_names)


def _fit(name, d):
    try:
        estimate, se = methods.METHODS[name](d)
        if not (np.all(np.isfinite(estimate)) and np.all(np.isfinite(se))):
            raise FloatingPointError("nonfinite estimate or standard error")
        return estimate, se, ""
    except Exception as exc:  # recorded; the summaries drop replicates with a failed fit
        return np.full(2, np.nan), np.full(2, np.nan), f"{type(exc).__name__}: {exc}"[:200]


def run_replicate(replicate: int, n: int) -> list[dict]:
    dgp, rules, refs = _STATE["dgp"], _STATE["rules"], _STATE["refs"]
    rep = design.draw_replicate(dgp, rules, replicate, n)
    tau = refs["tau"]
    X_l, T_l, pred_l = rep.X[rep.labeled], rep.T[rep.labeled], rep.pred[rep.labeled]
    rows = []
    for c in design.CENSORING_LEVELS:
        C = -np.log(rep.censor_uniform) / refs["censoring_rate"][str(c)]
        time, event = np.minimum(T_l, C), T_l <= C
        labelled = {}
        for m in design.UNLABELED_SIZES:
            u = rep.unlabeled_pool[:m]
            d = _core.Data(X_l, time, event, pred_l, rep.X[u], rep.pred[u], tau)
            for name in _STATE["methods"]:
                if name in LABELLED_ONLY:
                    labelled.setdefault(name, _fit(name, d))
                    estimate, se, message = labelled[name]
                else:
                    estimate, se, message = _fit(name, d)
                for j, coefficient in enumerate(("X1", "X2")):
                    rows.append({"replicate": replicate, "n": n, "m": m, "censoring": c,
                                 "method": name, "coefficient": coefficient,
                                 "estimate": repr(float(estimate[j])), "se": repr(float(se[j])),
                                 "message": message})
    return rows


def _done(path: Path, rows_per_replicate: int) -> set[int]:
    if not path.exists():
        return set()
    counts: dict[int, int] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            counts[int(row["replicate"])] = counts.get(int(row["replicate"]), 0) + 1
    return {r for r, k in counts.items() if k == rows_per_replicate}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--setting", choices=sorted(design.SETTINGS), required=True)
    parser.add_argument("--n", type=int, choices=design.LABELED_SIZES, required=True)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--first", type=int, default=1, help="first replicate (default 1)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--methods", default=",".join(methods.METHODS))
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    parser.add_argument("--surrogate-sd", type=lambda v: tuple(float(x) for x in v.split(",")),
                        default=None, help="noise SDs of Z1,Z2 (Settings 1 and 2 only)")
    args = parser.parse_args(argv)
    names = [m for m in args.methods.split(",") if m]
    unknown = sorted(set(names) - set(methods.METHODS))
    if unknown:
        parser.error(f"unknown methods {unknown}")
    if args.surrogate_sd is not None:
        if design.SETTINGS[args.setting].design not in ("correct", "time_varying") \
                or len(args.surrogate_sd) != 2:
            parser.error("--surrogate-sd takes two values and applies to Settings 1 and 2")
        if args.output_dir.resolve() == RESULTS.resolve():
            parser.error("--surrogate-sd needs an --output-dir other than results/simulation")

    refs = references(args.setting, args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / f"{args.setting}_n{args.n}.csv"
    per_replicate = len(design.CENSORING_LEVELS) * len(design.UNLABELED_SIZES) * len(names) * 2
    done = _done(path, per_replicate)
    todo = [r for r in range(args.first, args.first + args.replicates) if r not in done]
    print(f"[{args.setting} n={args.n}] tau = {refs['tau']:.3f}; {len(todo)} replicates to run",
          flush=True)
    new = not path.exists()
    with path.open("a", newline="") as handle, ProcessPoolExecutor(
            max_workers=args.workers, initializer=_init,
            initargs=(args.setting, refs, names, args.surrogate_sd)) as pool:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        for k, rows in enumerate(pool.map(run_replicate, todo, [args.n] * len(todo)), start=1):
            writer.writerows(rows)
            handle.flush()
            if k % 50 == 0 or k == len(todo):
                print(f"[{args.setting} n={args.n}] {k}/{len(todo)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
