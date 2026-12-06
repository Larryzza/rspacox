"""Target score with censoring weights from a Cox model for the censoring time given X.

Mirrors the research implementation ``cox_sada.scores.cond_ipcw_cox``.

Under censoring independent of T given X, with censoring hazard
``lambda_C(t | X) = lambda_C0(t) exp(gamma' X)``, the weights are
``w_i(t) = 1 / G_hat(t | X_i) = exp{Lambda_C0_hat(t-) exp(gamma_hat' X_i)}``,
and the target score is

    U(beta) = n^{-1} sum_i Delta_i I(Y_i <= tau) w_i(Y_i) {X_i - Xbar_w(beta, Y_i)},

where ``Xbar_w`` is the risk-set average of X with weights ``w_j(t) exp(beta' X_j)``: G differs
between subjects, so it no longer cancels from the risk-set average. The censoring model is fitted
by the Breslow partial likelihood of the censorings strictly before tau (only ``G(t-)`` for
``t <= tau`` enters), with the same X as the target score.

Influence contributions (``cox_ipcw_influence``):

    phi_i = int_0^tau {X_i - e(t)} w_i(t) dM_i(t)                          (known G)
          + int_0^tau kappa_C(u) / s_C0(u) dM^C_i(u)                         (Lambda_C0_hat)
          + {h - int_0^tau kappa_C(u) e_C(u)' dLambda_C0(u)} I_C^{-1}
            int_0^tau {X_i - e_C(u)} dM^C_i(u)                               (gamma_hat)

with ``dM_i = dN_i - R_i(t) exp(beta' X_i) dLambda*(t)``, ``dLambda* = d(n^{-1} sum_j w_j dN_j) / S0_w``,
``kappa_C(u) = E[int_(u,tau] {X - e(t)} exp(gamma' X) dM^{T*}(t)]`` estimated by its IPCW plug-in,
``h = E[int_0^tau Lambda_C(t- | X) {X - e(t)} X' dM^{T*}(t)]``, and ``s_C0``, ``e_C``, ``I_C`` the
risk-set quantities and information of the censoring Cox model. Without covariates in the
censoring model, ``exp(gamma' X) = 1``, the third line vanishes and the second is the reverse
Kaplan--Meier term ``int kappa(u) / y(u) dM^C_i(u)`` of the Kaplan--Meier target score in :mod:`srppcox._scores`.

Ties follow the Breslow convention: subjects with time ``>= t`` are at risk at ``t`` (also in the
censoring model, so a subject whose event is tied with a censoring stays at risk for it), and
``G(t)`` uses censorings strictly before ``t`` only.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np
from numpy.typing import ArrayLike, NDArray

MIN_G = 1e-8  # weights beyond 1 / MIN_G mean a violated positivity condition


@dataclass(frozen=True)
class CensoringFit:
    """Data on the grid of distinct times in (0, tau] and the fitted censoring Cox model."""

    X: NDArray[np.float64]            # (n, p) target covariates, also the censoring covariates
    group: NDArray[np.int64]          # each subject's grid index (K when its time is beyond tau)
    at_risk: NDArray[np.bool_]        # (n, K) R_ik = I(time_i >= grid_k)
    counted: NDArray[np.bool_]        # events at or before tau
    censored: NDArray[np.bool_]       # censorings strictly before tau
    gamma: NDArray[np.float64]
    r: NDArray[np.float64]            # exp(gamma' X_i - max), the shift absorbed by Lambda_C0
    d_lambda: NDArray[np.float64]     # (K,) Breslow increments of Lambda_C0
    lam_before: NDArray[np.float64]   # (K,) Lambda_C0(grid_k -)
    information: NDArray[np.float64]  # (p, p) n^{-1} observed information of gamma
    converged: bool

    @property
    def weights(self) -> NDArray[np.float64]:
        """(n, K) w_i(grid_k) = 1 / G(grid_k | X_i) where subject i is at risk, else 1 (never used)."""

        return np.exp(np.where(self.at_risk, self.lam_before[None, :] * self.r[:, None], 0.0))


_CACHE: dict[bytes, CensoringFit] = {}
_CACHE_SIZE = 16


def _key(X: NDArray, time: NDArray, event: NDArray, tau: float) -> bytes:
    h = hashlib.blake2b(digest_size=20)
    for a in (X, time, event.astype(np.int8)):
        h.update(np.ascontiguousarray(a).tobytes())
        h.update(str(a.shape).encode())
    h.update(repr(float(tau)).encode())
    return h.digest()


def _validated(X: ArrayLike, time: ArrayLike, event: ArrayLike, tau: float):
    covariates = np.asarray(X, dtype=float)
    times = np.asarray(time, dtype=float)
    events = np.asarray(event)
    if covariates.ndim != 2 or len(covariates) < 1:
        raise ValueError("X must be a nonempty two-dimensional array")
    n = len(covariates)
    if times.shape != (n,) or not np.all(np.isfinite(times)) or not np.all(times > 0):
        raise ValueError("time must contain one finite positive value per subject")
    if events.shape != (n,) or not np.all((events == 0) | (events == 1)):
        raise ValueError("event must contain one binary value per subject")
    if not np.all(np.isfinite(covariates)):
        raise ValueError("X values must all be finite")
    if not (np.isfinite(tau) and tau > 0):
        raise ValueError("tau must be finite and positive")
    return covariates, times, events.astype(bool)


def fit_censoring(X: ArrayLike, time: ArrayLike, event: ArrayLike, tau: float, *,
                  censoring_covariates: bool = True, max_iter: int = 50) -> CensoringFit:
    """Fit the Breslow Cox model of the censoring time on [0, tau) (cached on the data).

    ``censoring_covariates=False`` drops X from the censoring model (gamma = 0), which gives the
    Nelson--Aalen version of the marginal weights; used for checks.
    """

    covariates, times, events = _validated(X, time, event, tau)
    key = _key(covariates, times, events, tau) + bytes([censoring_covariates])
    if key in _CACHE:
        return _CACHE[key]
    n, p = covariates.shape
    grid = np.unique(times[times <= tau])
    K = len(grid)
    group = np.searchsorted(grid, times)
    group = np.where(times <= tau, group, K)
    at_risk = times[:, None] >= grid[None, :]
    counted = events & (times <= tau)
    censored = ~events & (times < tau)
    d_count = np.bincount(group[censored], minlength=K + 1)[:K].astype(float)
    x_censored = covariates[censored].sum(axis=0)

    gamma = np.zeros(p)
    converged = not censoring_covariates

    def pieces(g):
        eta = covariates @ g
        r = np.exp(eta - eta.max())
        a = at_risk * r[:, None]
        s0 = a.sum(axis=0)
        ebar = (a.T @ covariates) / s0[:, None]
        return eta, r, s0, ebar

    if censoring_covariates and d_count.sum() > 0:
        for _ in range(max_iter):
            eta, r, s0, ebar = pieces(gamma)
            score = x_censored - d_count @ ebar
            c = at_risk @ (d_count / s0)
            info = (covariates * (r * c)[:, None]).T @ covariates - (ebar * d_count[:, None]).T @ ebar
            step = np.linalg.solve(info, score)
            gamma = gamma + step
            if np.max(np.abs(step)) < 1e-10:
                converged = True
                break
    _, r, s0, ebar = pieces(gamma)
    d_lambda = d_count / s0
    lam_before = np.concatenate(([0.0], np.cumsum(d_lambda)[:-1]))
    c = at_risk @ (d_count / s0)
    info = (covariates * (r * c)[:, None]).T @ covariates - (ebar * d_count[:, None]).T @ ebar
    fit = CensoringFit(X=covariates, group=group, at_risk=at_risk, counted=counted, censored=censored,
                       gamma=gamma, r=r, d_lambda=d_lambda, lam_before=lam_before,
                       information=info / n, converged=bool(converged))
    if K and np.max(lam_before[np.minimum(group, K - 1)] * r) > -np.log(MIN_G):
        raise FloatingPointError("the fitted censoring survival G(t | X) of a subject at risk falls below 1e-8 "
                                 "before tau; reduce tau")
    if len(_CACHE) >= _CACHE_SIZE:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[key] = fit
    return fit


@dataclass(frozen=True)
class _Target:
    W: NDArray[np.float64]       # (n, K) weights
    B0: NDArray[np.float64]      # (n, K) R_jk w_jk exp(beta' X_j - max)
    s0: NDArray[np.float64]      # (K,)
    xbar: NDArray[np.float64]    # (K, p)
    w_event: NDArray[np.float64]  # (n,) w_i(Y_i) for counted events, else 0
    dnw: NDArray[np.float64]     # (K,) sum of event weights at each time


def _target(fit: CensoringFit, beta: ArrayLike, lam: NDArray[np.float64] | None = None) -> _Target:
    """Risk-set pieces of the weighted score; ``lam`` (n, K) overrides Lambda_C(t- | X_i) (checks)."""

    X = fit.X
    n, p = X.shape
    coefficients = np.asarray(beta, dtype=float)
    if coefficients.shape != (p,) or not np.all(np.isfinite(coefficients)):
        raise ValueError(f"beta must contain exactly {p} finite values")
    K = fit.at_risk.shape[1]
    W = fit.weights if lam is None else np.exp(np.where(fit.at_risk, lam, 0.0))
    eta = X @ coefficients
    e = np.exp(eta - eta.max())
    B0 = fit.at_risk * W * e[:, None]
    s0 = B0.sum(axis=0) / n
    xbar = (B0.T @ X) / n / s0[:, None]
    rows = np.flatnonzero(fit.counted)
    w_event = np.zeros(n)
    w_event[rows] = W[rows, fit.group[rows]]
    dnw = np.bincount(fit.group[rows], weights=w_event[rows], minlength=K)
    return _Target(W=W, B0=B0, s0=s0, xbar=xbar, w_event=w_event, dnw=dnw)


def _score(fit: CensoringFit, t: _Target) -> NDArray[np.float64]:
    X, rows = fit.X, np.flatnonzero(fit.counted)
    resid = X[rows] - t.xbar[fit.group[rows]]
    return (t.w_event[rows, None] * resid).sum(axis=0) / len(X)


def cox_ipcw_score(X: ArrayLike, time: ArrayLike, event: ArrayLike, beta: ArrayLike,
                        tau: float) -> NDArray[np.float64]:
    """Sample-average IPCW-tau Cox score with Cox-model censoring weights."""

    fit = fit_censoring(X, time, event, tau)
    return _score(fit, _target(fit, beta))


def cox_ipcw_derivative(X: ArrayLike, time: ArrayLike, event: ArrayLike,
                                   beta: ArrayLike, tau: float) -> NDArray[np.float64]:
    """Derivative of :func:`cox_ipcw_score` in beta (the weights do not depend on beta)."""

    fit = fit_censoring(X, time, event, tau)
    t = _target(fit, beta)
    Xm, n = fit.X, len(fit.X)
    c = t.dnw / t.s0
    second = (Xm * (t.B0 @ c)[:, None]).T @ Xm / n
    first = (t.xbar * t.dnw[:, None]).T @ t.xbar
    derivative = -(second - first) / n
    return (derivative + derivative.T) / 2.0


def cox_ipcw_influence(X: ArrayLike, time: ArrayLike, event: ArrayLike,
                                      beta: ArrayLike, tau: float, *,
                                      censoring_term: bool = True) -> NDArray[np.float64]:
    """Plug-in influence contributions (one row per subject); see the module docstring."""

    fit = fit_censoring(X, time, event, tau)
    t = _target(fit, beta)
    Xm = fit.X
    n, p = Xm.shape
    K = len(t.s0)
    g = np.minimum(fit.group, K - 1)  # beyond-tau subjects: index only used under a zero mask
    counted, censored = fit.counted, fit.censored

    # known-G part: event term minus Breslow compensator with dLambda* = (dnw / n) / s0
    d_star = t.dnw / n / t.s0
    B = t.B0 * d_star[None, :]
    own = np.where(counted[:, None], t.w_event[:, None] * (Xm - t.xbar[g]), 0.0)
    first = own - (B.sum(axis=1)[:, None] * Xm - B @ t.xbar)
    if not censoring_term:
        return first

    r, lam = fit.r, fit.lam_before
    # q_k: n^{-1} sum_j r_j (X_j - xbar_k) [w_j dN_j(t_k) - B_jk]; kappa_C(t_m) = sum_{k > m} q_k
    q = np.zeros((K, p))
    rows = np.flatnonzero(counted)
    np.add.at(q, fit.group[rows], (r[rows] * t.w_event[rows])[:, None] * (Xm[rows] - t.xbar[fit.group[rows]]))
    Br = B * r[:, None]
    q -= Br.T @ Xm - Br.sum(axis=0)[:, None] * t.xbar
    q /= n
    kappa = np.cumsum(q[::-1], axis=0)[::-1] - q

    # censoring model pieces
    A = fit.at_risk * r[:, None]
    sc0 = A.sum(axis=0) / n
    ec = (A.T @ Xm) / n / sc0[:, None]
    dlc = fit.d_lambda
    jump = kappa / sc0[:, None]                                    # (K, p)
    second = np.where(censored[:, None], jump[g], 0.0) - r[:, None] * (fit.at_risk @ (dlc[:, None] * jump))
    # gamma_hat: I_C^{-1} int {X_i - e_C} dM^C_i
    u = np.where(censored[:, None], Xm - ec[g], 0.0) - r[:, None] * (
        (fit.at_risk @ dlc)[:, None] * Xm - fit.at_risk @ (dlc[:, None] * ec))
    psi = np.linalg.solve(fit.information, u.T).T                   # (n, p)
    # h = n^{-1} sum_j sum_k Lambda_C0(t_k-) r_j (X_j - xbar_k) X_j' [w_j dN_j(t_k) - B_jk]
    a_ev = np.where(counted, lam[g] * r * t.w_event, 0.0)
    h = ((a_ev[:, None] * (Xm - t.xbar[g])).T @ Xm
         - ((r * (B @ lam))[:, None] * Xm - r[:, None] * ((B * lam[None, :]) @ t.xbar)).T @ Xm) / n
    c = (kappa * dlc[:, None]).T @ ec
    third = psi @ (h - c).T
    return first + second + third
