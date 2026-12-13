"""The RSPA-Cox estimator: user-facing function and result object."""

from __future__ import annotations

from dataclasses import dataclass, field
import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from rspacox import _core

SOLVERS = ("one_step", "root")
MIN_FOLD_SIZE = 2


@dataclass(frozen=True)
class SupervisedResult:
    """Labeled-only IPCW Cox fit truncated at tau."""

    coef: NDArray[np.float64]
    vcov: NDArray[np.float64]

    @property
    def se(self) -> NDArray[np.float64]:
        return np.sqrt(np.diag(self.vcov))


@dataclass(frozen=True)
class RSPACoxResult:
    """Result of :func:`rspacox`.

    ``weight_matrix`` is the fold-size weighted average of ``fold_weight_matrices``
    (one matrix without cross-fitting). ``folds`` gives each labeled subject's fold
    (1, ..., n_folds), or ``None`` without cross-fitting.
    """

    coef: NDArray[np.float64]
    vcov: NDArray[np.float64]
    names: tuple[str, ...]
    supervised: SupervisedResult
    weight_matrix: NDArray[np.float64]
    fold_weight_matrices: tuple[NDArray[np.float64], ...]
    folds: NDArray[np.int64] | None
    tau: float
    crossfit: bool
    n_folds: int
    censoring: str
    solver: str
    converged: bool
    residual_norm: float
    message: str
    n_labeled: int
    n_unlabeled: int
    n_events_tau: int
    n_blackboxes: int
    _detail: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def se(self) -> NDArray[np.float64]:
        return np.sqrt(np.diag(self.vcov))

    @property
    def se_ratio(self) -> NDArray[np.float64]:
        """Standard errors relative to the supervised (labeled-only) fit."""

        return self.se / self.supervised.se

    def confint(self, level: float = 0.95) -> NDArray[np.float64]:
        """Wald confidence intervals, one row ``(lower, upper)`` per coefficient."""

        if not 0 < level < 1:
            raise ValueError("level must be between 0 and 1")
        z = stats.norm.ppf(0.5 + level / 2)
        return np.column_stack([self.coef - z * self.se, self.coef + z * self.se])

    def table(self) -> dict[str, NDArray]:
        z = self.coef / self.se
        return {"name": np.asarray(self.names), "coef": self.coef, "se": self.se, "z": z,
                "p": 2 * stats.norm.sf(np.abs(z)), "se_supervised": self.supervised.se,
                "se_ratio": self.se_ratio}

    def summary(self) -> str:
        t = self.table()
        width = max(8, *(len(name) for name in self.names))
        cf = f"{self.n_folds}-fold cross-fitting" if self.crossfit else "no cross-fitting"
        weights = "Cox model for censoring given X" if self.censoring == "cox" else "Kaplan-Meier"
        lines = [
            f"RSPA-Cox (IPCW Cox truncated at tau = {self.tau:g}; censoring weights: {weights}; "
            f"{cf}; solver {self.solver})",
            f"labeled n = {self.n_labeled} ({self.n_events_tau} events by tau), "
            f"unlabeled m = {self.n_unlabeled}, black boxes K = {self.n_blackboxes}",
            "",
            f"{'':{width}s} {'coef':>10s} {'se':>10s} {'z':>8s} {'p':>10s} {'se_sup':>10s} {'ratio':>7s}",
        ]
        for i, name in enumerate(self.names):
            lines.append(
                f"{name:{width}s} {t['coef'][i]:10.4f} {t['se'][i]:10.4f} {t['z'][i]:8.2f} "
                f"{t['p'][i]:10.3g} {t['se_supervised'][i]:10.4f} {t['se_ratio'][i]:7.3f}")
        if not self.converged:
            lines += ["", f"warning: not converged ({self.message})"]
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def rspacox(
    X: ArrayLike,
    time: ArrayLike,
    event: ArrayLike,
    pred: ArrayLike,
    X_unlabeled: ArrayLike,
    pred_unlabeled: ArrayLike,
    *,
    tau: float,
    censoring: str = "km",
    crossfit: bool = False,
    n_folds: int = 5,
    folds: ArrayLike | None = None,
    seed: int | None = None,
    solver: str = "one_step",
    tol: float = 1e-8,
    max_iter: int = 1000,
) -> RSPACoxResult:
    """Fit the working Cox model with RSPA-Cox.

    Parameters
    ----------
    X, time, event
        Labeled covariates ``(n, p)``, follow-up times and event indicators (1 = event).
    pred
        Predicted event times of the labeled subjects, ``(n,)`` for one black box or
        ``(n, K)`` for ``K``; on the time scale of ``time``, larger for a later event, and
        ``inf`` when no event is expected. Only their ordering and whether they fall before
        ``tau`` are used, so risk scores and linear predictors, which order subjects the
        other way, must be converted to times first. The predictions must not
        use the outcomes of the labeled or unlabeled subjects.
    X_unlabeled, pred_unlabeled
        Covariates ``(m, p)`` and predicted event times ``(m,)`` or ``(m, K)`` of the
        unlabeled subjects.
    tau
        Truncation time: events and pseudo events after ``tau`` are not counted.
    censoring
        How the inverse probability of censoring weights are estimated: ``"km"`` (reverse
        Kaplan--Meier, for censoring independent of the event time and of ``X``) or ``"cox"``
        (a Cox model for the censoring time given ``X``, for censoring that depends on ``X``;
        requires the censoring time to be independent of the event time given ``X``). With
        ``"cox"`` the risk sets are weighted as well and the variance accounts for estimating
        the censoring model.
    crossfit
        Estimate the weight applied to each labeled fold without that fold.
    n_folds, folds, seed
        With ``crossfit``: the number of random folds and their seed, or ``folds``,
        one fold label per labeled subject.
    solver
        ``"one_step"`` (one Newton step from the supervised estimate) or ``"root"``
        (the root of the estimating equation).
    tol, max_iter
        Tolerance and maximum number of function evaluations of the root solver.

    ``X`` and ``pred`` may be pandas objects; their column names are then used.
    """

    names = _column_names(X, "x")
    if censoring not in _core.CENSORING:
        raise ValueError(f"censoring must be one of {_core.CENSORING}")
    d = _validated_data(X, time, event, pred, X_unlabeled, pred_unlabeled, tau, censoring)
    if len(names) != d.X.shape[1]:
        names = tuple(f"x{j + 1}" for j in range(d.X.shape[1]))
    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {SOLVERS}")
    fold_rows, labels = _fold_rows(d.n, crossfit, n_folds, folds, seed)

    supervised = _core.fit_supervised(d)
    if not supervised.converged:
        raise RuntimeError(f"the supervised fit did not converge: {supervised.message}")
    beta_sup = supervised.beta
    vcov_sup = _core.supervised_vcov(d, beta_sup)

    unlabeled_fraction = d.m / (d.n + d.m)
    estimates, plugins = [], []
    for f, rows in enumerate(fold_rows, start=1):
        if crossfit:
            retained = d.subset(np.setdiff1d(np.arange(d.n), rows))
            plugin = _core.fit_supervised(retained)
            if not plugin.converged:
                raise RuntimeError(f"the supervised fit without fold {f} did not converge: "
                                   f"{plugin.message}")
        else:
            retained, plugin = d, supervised
        plugins.append(plugin.beta)
        estimates.append(_core.optimal_weight(retained, plugin.beta, unlabeled_fraction))
    weights = tuple(e.weight for e in estimates)
    average_weight = sum((len(rows) / d.n) * w for rows, w in zip(fold_rows, weights))

    def eq(beta):
        return _core.equation(beta, d, fold_rows, weights)

    if solver == "one_step":
        sol = _core.solve_one_step(eq, beta_sup, d)
    else:
        sol = _core.solve_root(eq, beta_sup, tol, max_iter)
    if sol.converged:
        vcov = _core.rspa_vcov(d, sol.beta, fold_rows, weights, average_weight)
    else:
        warnings.warn(f"RSPA-Cox did not converge: {sol.message}", RuntimeWarning, stacklevel=2)
        vcov = np.full((d.X.shape[1],) * 2, np.nan)

    return RSPACoxResult(
        coef=sol.beta, vcov=vcov, names=names,
        supervised=SupervisedResult(coef=beta_sup, vcov=vcov_sup),
        weight_matrix=average_weight, fold_weight_matrices=weights, folds=labels,
        tau=d.tau, crossfit=crossfit, n_folds=len(fold_rows) if crossfit else 1, censoring=censoring,
        solver=solver,
        converged=sol.converged, residual_norm=sol.residual_norm, message=sol.message,
        n_labeled=d.n, n_unlabeled=d.m, n_events_tau=int(np.sum(d.event & (d.time <= d.tau))),
        n_blackboxes=d.k,
        _detail={"fold_plugin_beta": tuple(plugins),
                 "fold_sigma_a": tuple(e.sigma_a for e in estimates),
                 "fold_gamma": tuple(e.gamma for e in estimates)},
    )


def _column_names(X, prefix: str) -> tuple[str, ...]:
    columns = getattr(X, "columns", None)
    if columns is not None:
        return tuple(str(c) for c in columns)
    shape = np.shape(X)
    p = 1 if len(shape) == 1 else shape[1]
    return tuple(f"{prefix}{j + 1}" for j in range(p))


PRED_MESSAGE = ("must hold predicted event times: positive, larger for a later event, and Inf "
                "when no event is expected; risk scores and linear predictors are not "
                "predicted times")


def _predictions(value, name: str, rows: int) -> NDArray[np.float64]:
    array = _matrix(value, name, rows, allow_inf=True)
    if np.any(np.isnan(array)) or np.any(array <= 0):
        raise ValueError(f"{name} {PRED_MESSAGE}")
    return array


def _matrix(value, name: str, rows: int | None = None, *,
            allow_inf: bool = False) -> NDArray[np.float64]:
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError(f"{name} must be a nonempty vector or two-dimensional array")
    if rows is not None and array.shape[0] != rows:
        raise ValueError(f"{name} must have {rows} rows")
    if allow_inf:
        return array
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite (no missing values)")
    return array


def _validated_data(X, time, event, pred, X_u, pred_u, tau, censoring="km") -> _core.Data:
    X = _matrix(X, "X")
    n, p = X.shape
    time = np.asarray(time, dtype=float)
    if time.shape != (n,) or not np.all(np.isfinite(time)) or not np.all(time > 0):
        raise ValueError(f"time must hold {n} finite positive values")
    event_raw = np.asarray(event)
    if event_raw.shape != (n,) or not np.all((event_raw == 0) | (event_raw == 1)):
        raise ValueError(f"event must hold {n} values that are 0 or 1")
    pred = _predictions(pred, "pred", n)
    X_u = _matrix(X_u, "X_unlabeled")
    if X_u.shape[1] != p:
        raise ValueError(f"X_unlabeled must have the {p} columns of X")
    pred_u = _predictions(pred_u, "pred_unlabeled", len(X_u))
    if pred_u.shape[1] != pred.shape[1]:
        raise ValueError("pred and pred_unlabeled must have the same number of black boxes")
    tau = float(tau)
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be positive and finite")
    return _core.Data(X=X, time=time, event=event_raw.astype(bool), pred=pred, X_u=X_u,
                      pred_u=pred_u, tau=tau, censoring=censoring)


def _fold_rows(n: int, crossfit: bool, n_folds: int, folds, seed):
    if not crossfit:
        if folds is not None:
            raise ValueError("folds is used only with crossfit=True")
        return (np.arange(n),), None
    if folds is not None:
        labels = np.asarray(folds)
        if labels.shape != (n,):
            raise ValueError(f"folds must hold one label per labeled subject ({n})")
        values = np.unique(labels)
        rows = tuple(np.flatnonzero(labels == v) for v in values)
    else:
        if isinstance(n_folds, bool) or not isinstance(n_folds, (int, np.integer)) or n_folds < 2:
            raise ValueError("n_folds must be an integer of at least 2")
        shuffled = np.random.default_rng(seed).permutation(n)
        rows = tuple(np.sort(part) for part in np.array_split(shuffled, n_folds))
    if len(rows) < 2:
        raise ValueError("cross-fitting needs at least 2 folds")
    if any(len(r) < MIN_FOLD_SIZE for r in rows):
        raise ValueError(f"every fold must hold at least {MIN_FOLD_SIZE} labeled subjects")
    index = np.empty(n, dtype=np.int64)
    for f, r in enumerate(rows, start=1):
        index[r] = f
    return rows, index
