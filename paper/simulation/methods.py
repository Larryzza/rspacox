"""Estimators compared in the simulations.

- labelled-only: the IPCW Cox estimator truncated at tau (the package's supervised fit);
- RSPA-Cox with prediction rule 1, rule 2 or both, by the one-step estimator (default) and
  by the root of the estimating equation, fitted with ``rspacox.rspacox``.

Every function returns (estimate, standard error) or raises on failure.
"""

from __future__ import annotations

import numpy as np

import rspacox
from rspacox import _core


def labelled_ipcw(d: _core.Data):
    fit = _core.fit_supervised(d)
    if not fit.converged:
        raise RuntimeError(fit.message)
    return fit.beta, np.sqrt(np.diag(_core.supervised_vcov(d, fit.beta)))


def rspa(d: _core.Data, solver: str):
    fit = rspacox.rspacox(d.X, d.time, d.event.astype(int), d.pred, d.X_u, d.pred_u,
                          tau=d.tau, solver=solver)
    if not fit.converged:
        raise RuntimeError(fit.message)
    return fit.coef, fit.se


def _rules(d: _core.Data, columns: tuple[int, ...]) -> _core.Data:
    return _core.Data(d.X, d.time, d.event, d.pred[:, columns], d.X_u, d.pred_u[:, columns], d.tau)


RULE_SETS = {"rule1": (0,), "rule2": (1,), "joint": (0, 1)}

METHODS = {
    "labelled": lambda d: labelled_ipcw(d),
    **{f"rspa_{r}": (lambda d, c=c: rspa(_rules(d, c), "one_step")) for r, c in RULE_SETS.items()},
    **{f"rspa_root_{r}": (lambda d, c=c: rspa(_rules(d, c), "root")) for r, c in RULE_SETS.items()},
}
