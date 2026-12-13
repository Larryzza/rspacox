"""Risk-set sums at every distinct time, by sorting and reverse cumulative sums.

Breslow convention: subjects whose time equals ``t`` are at risk at ``t``.
Weights are ``exp(eta - max(eta))``; a range of ``eta`` wider than
``MAX_ETA_RANGE`` would underflow some weights, so it raises instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

MAX_ETA_RANGE = 600.0


@dataclass(frozen=True)
class RiskSets:
    """Risk-set sums at the distinct times, in increasing time order."""

    group: NDArray[np.int64]        # each subject's index among the distinct times
    times: NDArray[np.float64]
    weights: NDArray[np.float64]    # exp(eta - max(eta)), one per subject
    s0: NDArray[np.float64]         # sum of weights over the risk set
    xbar: NDArray[np.float64]       # weighted mean of X over the risk set
    v: NDArray[np.float64] | None   # weighted covariance of X over the risk set
    at_risk: NDArray[np.float64]    # number of subjects in the risk set

    def by_group(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """Sum per-subject ``values`` (first axis) within each distinct time."""

        out = np.zeros((len(self.times),) + np.shape(values)[1:])
        np.add.at(out, self.group, values)
        return out


def risk_sets(X: NDArray[np.float64], time: NDArray[np.float64], beta: NDArray[np.float64],
              *, second_moment: bool = False) -> RiskSets:
    eta = X @ beta
    if len(eta) and np.ptp(eta) > MAX_ETA_RANGE:
        raise FloatingPointError(
            "the range of the linear predictor is too wide; standardize the covariates")
    weights = np.exp(eta - np.max(eta))
    times, group = np.unique(time, return_inverse=True)
    k = len(times)

    def reverse_cumsum(values: NDArray[np.float64]) -> NDArray[np.float64]:
        per_time = np.zeros((k,) + values.shape[1:])
        np.add.at(per_time, group, values)
        return np.cumsum(per_time[::-1], axis=0)[::-1]

    s0 = reverse_cumsum(weights)
    xbar = reverse_cumsum(weights[:, None] * X) / s0[:, None]
    v = None
    if second_moment:
        s2 = reverse_cumsum(weights[:, None, None] * X[:, :, None] * X[:, None, :])
        v = s2 / s0[:, None, None] - xbar[:, :, None] * xbar[:, None, :]
    at_risk = reverse_cumsum(np.ones(len(time)))
    return RiskSets(group=group, times=times, weights=weights, s0=s0, xbar=xbar, v=v,
                    at_risk=at_risk)


def breslow_residual_integral(X: NDArray[np.float64], sets: RiskSets,
                              jump: NDArray[np.float64]) -> NDArray[np.float64]:
    """``sum_{t_k <= time_i} jump_k * w_i * (X_i - xbar_k)`` for every subject ``i``.

    ``jump_k`` is the hazard increment at the k-th distinct time divided by ``s0_k``.
    """

    a = np.cumsum(jump)
    b = np.cumsum(jump[:, None] * sets.xbar, axis=0)
    g = sets.group
    return sets.weights[:, None] * (X * a[g][:, None] - b[g])
