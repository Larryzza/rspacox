"""Supervised fit, optimal weights, the SRPP-Cox estimating equation, and variances.

Notation: ``n`` labeled and ``m`` unlabeled subjects, ``N = n + m``, ``p`` covariates,
``K`` black boxes. Weight matrices have shape ``(p, K p)``; auxiliary score
differences are stacked black box by black box.

The estimating equation, with labeled folds ``f`` (one fold, all labeled subjects,
without cross-fitting) and weight ``W_f`` estimated without fold ``f``:

    U(beta) + sum_f (n_f / n) W_f [S_U,k(beta) - S_L,f,k(beta)]_k = 0,

where ``U`` is the labeled IPCW target score (reverse Kaplan--Meier weights, or weights from a
Cox model of the censoring time on X with ``censoring="cox"``), ``S_U,k`` the pseudo score of black box
``k`` on the unlabeled sample and ``S_L,f,k`` that on the labeled fold ``f``, with
risk sets formed within the fold.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import root

from srppcox._censoring import cox_ipcw_derivative, cox_ipcw_influence, cox_ipcw_score
from srppcox._scores import (
    ipcw_derivative,
    ipcw_influence,
    ipcw_score,
    pseudo_influence,
    pseudo_score,
)

CENSORING = ("km", "cox")


@dataclass(frozen=True)
class Data:
    X: NDArray[np.float64]           # labeled covariates (n, p)
    time: NDArray[np.float64]
    event: NDArray[np.bool_]
    pred: NDArray[np.float64]        # labeled predicted times (n, K)
    X_u: NDArray[np.float64]         # unlabeled covariates (m, p)
    pred_u: NDArray[np.float64]      # unlabeled predicted times (m, K)
    tau: float
    censoring: str = "km"            # "km" or "cox": how the IPCW weights are estimated

    @property
    def n(self) -> int:
        return len(self.X)

    @property
    def m(self) -> int:
        return len(self.X_u)

    @property
    def k(self) -> int:
        return self.pred.shape[1]

    def subset(self, rows: NDArray[np.int64]) -> "Data":
        return Data(self.X[rows], self.time[rows], self.event[rows], self.pred[rows],
                    self.X_u, self.pred_u, self.tau, self.censoring)


# ----------------------------------------------------------------------------- target score

def target_score(d: Data, beta: NDArray[np.float64]) -> NDArray[np.float64]:
    f = cox_ipcw_score if d.censoring == "cox" else ipcw_score
    return f(d.X, d.time, d.event, beta, d.tau)


def target_derivative(d: Data, beta: NDArray[np.float64]) -> NDArray[np.float64]:
    f = cox_ipcw_derivative if d.censoring == "cox" else ipcw_derivative
    return f(d.X, d.time, d.event, beta, d.tau)


def target_influence(d: Data, beta: NDArray[np.float64]) -> NDArray[np.float64]:
    f = cox_ipcw_influence if d.censoring == "cox" else ipcw_influence
    return f(d.X, d.time, d.event, beta, d.tau)


# ----------------------------------------------------------------------------- supervised

@dataclass(frozen=True)
class SupervisedFit:
    beta: NDArray[np.float64]
    converged: bool
    score_norm: float
    message: str


def fit_supervised(d: Data, tol: float = 1e-7, max_iter: int = 1000) -> SupervisedFit:
    """Solve the labeled IPCW score by Newton iteration with step halving on the score norm."""

    if not np.any(d.event & (d.time <= d.tau)):
        raise ValueError("no labeled event at or before tau")
    beta = np.zeros(d.X.shape[1])
    value = target_score(d, beta)
    norm = float(np.linalg.norm(value))
    score_tolerance = max(10.0 * tol, 1e-8)
    message = "maximum Newton iterations reached"
    for _ in range(max_iter):
        derivative = target_derivative(d, beta)
        try:
            step = np.linalg.solve(derivative, value)
        except np.linalg.LinAlgError:
            message = "singular score derivative"
            break
        size = 1.0
        while True:
            candidate = beta - size * step
            candidate_value = target_score(d, candidate)
            candidate_norm = float(np.linalg.norm(candidate_value))
            if candidate_norm < norm or size < 1e-8:
                break
            size /= 2.0
        improved = candidate_norm < norm
        if improved:
            beta, value, norm = candidate, candidate_value, candidate_norm
        if norm <= 1e-12 or not improved:
            message = "target score solved" if norm <= score_tolerance else "no further decrease"
            break
    converged = bool(norm <= score_tolerance and np.all(np.isfinite(beta)))
    return SupervisedFit(beta=beta, converged=converged, score_norm=norm, message=message)


def sandwich(h: NDArray[np.float64], meat: NDArray[np.float64], n: int) -> NDArray[np.float64]:
    vcov = np.linalg.solve(h, np.linalg.solve(h, meat).T).T / n
    return (vcov + vcov.T) / 2.0


def centered_covariance(rows: NDArray[np.float64]) -> NDArray[np.float64]:
    centered = rows - rows.mean(axis=0, keepdims=True)
    cov = centered.T @ centered / len(rows)
    return (cov + cov.T) / 2.0


def supervised_vcov(d: Data, beta: NDArray[np.float64]) -> NDArray[np.float64]:
    influence = target_influence(d, beta)
    h = target_derivative(d, beta)
    return sandwich(h, centered_covariance(influence), d.n)


# ----------------------------------------------------------------------------- weights

def auxiliary_influences(d: Data, beta: NDArray[np.float64]) -> NDArray[np.float64]:
    """Pseudo-score influences on the pooled sample (labeled rows first), ``(N, K p)``."""

    X = np.vstack([d.X, d.X_u])
    pred = np.vstack([d.pred, d.pred_u])
    return np.concatenate([pseudo_influence(X, pred[:, k], beta, d.tau) for k in range(d.k)],
                          axis=1)


@dataclass(frozen=True)
class WeightEstimate:
    weight: NDArray[np.float64]      # (p, K p)
    sigma_a: NDArray[np.float64]     # (K p, K p)
    gamma: NDArray[np.float64]       # (K p, p)


def optimal_weight(d: Data, beta: NDArray[np.float64], unlabeled_fraction: float,
                   rcond: float = 1e-12) -> WeightEstimate:
    """Plug-in ``W = (m / N) (Sigma_A^{-1} Gamma)^T`` from the labeled and unlabeled data in ``d``.

    ``Sigma_A`` is the covariance of the pseudo-score influences over the pooled sample and
    ``Gamma`` their covariance with the target influences over the labeled sample.
    ``unlabeled_fraction`` is ``m / N`` of the full design.
    """

    target = target_influence(d, beta)
    auxiliary = auxiliary_influences(d, beta)
    target_c = target - target.mean(axis=0)
    aux_c = auxiliary - auxiliary.mean(axis=0)
    sigma_a = aux_c.T @ aux_c / len(auxiliary)
    aux_l = auxiliary[: d.n]
    gamma = (aux_l - aux_l.mean(axis=0)).T @ target_c / d.n
    if np.linalg.matrix_rank(sigma_a) < sigma_a.shape[0]:
        orientation = np.linalg.pinv(sigma_a, rcond=rcond) @ gamma
    else:
        orientation = np.linalg.solve(sigma_a, gamma)
    weight = (unlabeled_fraction * orientation).T
    if not np.all(np.isfinite(weight)):
        raise FloatingPointError("the optimal weight is not finite")
    return WeightEstimate(weight=weight, sigma_a=sigma_a, gamma=gamma)


# ----------------------------------------------------------------------------- equation

def equation(beta: NDArray[np.float64], d: Data, fold_rows: tuple[NDArray[np.int64], ...],
             weights: tuple[NDArray[np.float64], ...]) -> NDArray[np.float64]:
    total = target_score(d, beta)
    unlabeled = [pseudo_score(d.X_u, d.pred_u[:, k], beta, d.tau) for k in range(d.k)]
    for rows, weight in zip(fold_rows, weights, strict=True):
        differences = np.concatenate([
            unlabeled[k] - pseudo_score(d.X[rows], d.pred[rows, k], beta, d.tau)
            for k in range(d.k)
        ])
        total = total + (len(rows) / d.n) * (weight @ differences)
    return total


@dataclass(frozen=True)
class Solution:
    beta: NDArray[np.float64]
    residual_norm: float
    converged: bool
    message: str


def solve_one_step(eq, start: NDArray[np.float64], d: Data) -> Solution:
    """One Newton step from the supervised estimate, with the target-score derivative."""

    h = target_derivative(d, start)
    beta = start - np.linalg.solve(h, eq(start))
    if not np.all(np.isfinite(beta)):
        raise FloatingPointError("the one-step update is not finite")
    return Solution(beta, float(np.linalg.norm(eq(beta))), True,
                    "one-step Newton update from the supervised estimate")


def solve_root(eq, start: NDArray[np.float64], tol: float, max_iter: int) -> Solution:
    """Root of the equation (hybrid method, restarted with Levenberg-Marquardt if it stalls)."""

    solution = root(eq, start, method="hybr", options={"xtol": tol, "maxfev": max_iter})
    beta = np.asarray(solution.x, dtype=float)
    if not np.all(np.isfinite(beta)):
        raise FloatingPointError("the root solver returned nonfinite coefficients")
    norm = float(np.linalg.norm(eq(beta)))
    norm_tolerance = max(10.0 * tol, 1e-6)
    converged = bool(solution.success and norm <= norm_tolerance)
    message = str(solution.message)
    if not converged:
        retry = root(eq, beta, method="lm", options={"xtol": tol, "maxiter": max_iter})
        retry_beta = np.asarray(retry.x, dtype=float)
        if np.all(np.isfinite(retry_beta)):
            retry_norm = float(np.linalg.norm(eq(retry_beta)))
            if retry_norm < norm:
                beta, norm = retry_beta, retry_norm
                converged = bool(norm <= norm_tolerance)
                message = f"hybr stalled; Levenberg-Marquardt restart: {retry.message}"
    if not converged:
        message = f"{message}; residual norm {norm:.3e} exceeds {norm_tolerance:.3e}"
    return Solution(beta, norm, converged, message)


# ----------------------------------------------------------------------------- variance

def srpp_vcov(d: Data, beta: NDArray[np.float64], fold_rows: tuple[NDArray[np.int64], ...],
              weights: tuple[NDArray[np.float64], ...],
              average_weight: NDArray[np.float64]) -> NDArray[np.float64]:
    """Sandwich variance at ``beta`` with the weights held fixed.

    Each labeled subject is scored with the weight of its own fold; the unlabeled pseudo
    score is shared by every fold, so unlabeled subjects carry the fold-size weighted
    average weight.
    """

    target = target_influence(d, beta)
    auxiliary = auxiliary_influences(d, beta)
    aux_l, aux_u = auxiliary[: d.n], auxiliary[d.n:]
    zeta_l = target.copy()
    for rows, weight in zip(fold_rows, weights, strict=True):
        zeta_l[rows] -= aux_l[rows] @ weight.T
    zeta_u = aux_u @ average_weight.T
    v_g = centered_covariance(zeta_l) + (d.n / d.m) * centered_covariance(zeta_u)
    h = target_derivative(d, beta)
    return sandwich(h, v_g, d.n)
