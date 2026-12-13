"""Target (IPCW Cox truncated at tau) and auxiliary (pseudo Cox) scores and influences.

Target score on the labeled sample:

    U(beta) = n^{-1} sum_i Delta_i I(Y_i <= tau) {X_i - Xbar(beta, Y_i)} / G_hat(Y_i),

with ``G_hat`` the left-continuous reverse Kaplan--Meier estimate of ``P(C >= t)``,
which uses censorings strictly before ``t``.

Auxiliary score of one black box on any sample: the Breslow Cox score of
``(X, T_hat, I(T_hat <= tau))``. Every subject has a pseudo event at its predicted
time ``T_hat``; only those at or before ``tau`` are counted, and every subject stays
in the risk sets.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from rspacox._risk_sets import breslow_residual_integral, risk_sets


@dataclass(frozen=True)
class _IPCWGrouped:
    group: NDArray[np.int64]
    weights: NDArray[np.float64]
    s0: NDArray[np.float64]
    xbar: NDArray[np.float64]
    v: NDArray[np.float64]
    at_risk: NDArray[np.float64]
    events: NDArray[np.float64]     # counted events (time <= tau) at each distinct time
    censored: NDArray[np.float64]   # censorings at each distinct time
    event_x: NDArray[np.float64]    # sum of X over the counted events
    inverse_g: NDArray[np.float64]  # 1 / G_hat at the times with counted events, else 0


def _ipcw_grouped(X, time, event, beta, tau) -> _IPCWGrouped:
    sets = risk_sets(X, time, beta, second_moment=True)
    counted = event & (time <= tau)
    censored = sets.by_group((~event).astype(float))
    g_hat = np.concatenate(([1.0], np.cumprod(1.0 - censored / sets.at_risk)[:-1]))
    events = sets.by_group(counted.astype(float))
    used = events > 0
    if np.any(g_hat[used] <= 0):
        raise FloatingPointError(
            "the reverse Kaplan-Meier estimate reaches zero before tau; reduce tau")
    inverse_g = np.where(used, 1.0 / np.where(used, g_hat, 1.0), 0.0)
    return _IPCWGrouped(
        group=sets.group, weights=sets.weights, s0=sets.s0, xbar=sets.xbar, v=sets.v,
        at_risk=sets.at_risk, events=events, censored=censored,
        event_x=sets.by_group(np.where(counted[:, None], X, 0.0)), inverse_g=inverse_g,
    )


def ipcw_score(X, time, event, beta, tau) -> NDArray[np.float64]:
    gr = _ipcw_grouped(X, time, event, beta, tau)
    total = (gr.event_x - gr.events[:, None] * gr.xbar) * gr.inverse_g[:, None]
    return total.sum(axis=0) / len(X)


def ipcw_derivative(X, time, event, beta, tau) -> NDArray[np.float64]:
    gr = _ipcw_grouped(X, time, event, beta, tau)
    derivative = -np.tensordot(gr.events * gr.inverse_g, gr.v, axes=(0, 0)) / len(X)
    return (derivative + derivative.T) / 2.0


def ipcw_influence(X, time, event, beta, tau) -> NDArray[np.float64]:
    """Plug-in influence contributions of the IPCW score, one row per subject.

    The first part is the Breslow residual integral weighted by ``1 / G_hat``; the
    second is the contribution of estimating ``G`` by reverse Kaplan--Meier.
    """

    gr = _ipcw_grouped(X, time, event, beta, tau)
    n = len(X)
    g = gr.group
    jump = gr.events * gr.inverse_g / gr.s0
    a = np.cumsum(jump)
    b = np.cumsum(jump[:, None] * gr.xbar, axis=0)
    counted = event & (time <= tau)
    own = np.where(counted[:, None], (X - gr.xbar[g]) * gr.inverse_g[g][:, None], 0.0)
    first = own - gr.weights[:, None] * (X * a[g][:, None] - b[g])
    per_time = (gr.event_x - gr.events[:, None] * gr.xbar) * gr.inverse_g[:, None] / n
    kappa = np.cumsum(per_time[::-1], axis=0)[::-1] - per_time
    km_jump = kappa / (gr.at_risk / n)[:, None]
    compensator = np.cumsum(km_jump * (gr.censored / gr.at_risk)[:, None], axis=0)
    second = np.where((~event)[:, None], km_jump[g], 0.0) - compensator[g]
    return first + second


def pseudo_score(X, predicted_time, beta, tau) -> NDArray[np.float64]:
    """Sample-average Breslow Cox score of the pseudo events ``I(T_hat <= tau)``."""

    counted = predicted_time <= tau
    if not np.any(counted):
        return np.zeros(X.shape[1])
    sets = risk_sets(X, predicted_time, beta)
    terms = X[counted] - sets.xbar[sets.group[counted]]
    return terms.sum(axis=0) / len(X)


def pseudo_influence(X, predicted_time, beta, tau) -> NDArray[np.float64]:
    """Plug-in influence contributions of one black box's pseudo score, one row per subject."""

    sets = risk_sets(X, predicted_time, beta)
    counted = predicted_time <= tau
    jump = sets.by_group(counted.astype(float)) / sets.s0
    event_terms = np.where(counted[:, None], X - sets.xbar[sets.group], 0.0)
    return event_terms - event_terms.mean(axis=0) - breslow_residual_integral(X, sets, jump)
