"""Simulation design: data-generating processes, prediction rules and reference values.

Settings (Section 3 and Section S10 of the paper). X = (X1, X2) are the covariates of the
working Cox model; Z = (Z1, Z2) are available to the prediction rules only.

- Setting 1 (``s1``, correctly specified): X1 ~ Bernoulli(0.5), X2 ~ N(0, 1),
  lambda(t | X) = lambda0 exp(X beta); Zj = log T + mu_j + sigma_j e_j.
- Setting 2 (``s2``, time-varying effect): as Setting 1, but the X1 coefficient changes
  from beta1 to ``late_beta1`` at ``change_time``.
- Setting 3 (``s3``, omitted covariates): Z1, Z2 ~ N(0, 1) independent of X and
  lambda(t | X, Z) = lambda0 exp(X beta + gamma1 Z1 + gamma2 Z2).
- Settings 4 and 5 (``s4``, ``s5``, nonlinear): X1 ~ Bernoulli(0.5),
  X2 ~ Uniform(-3^(1/2), 3^(1/2)), lambda(t | X) = lambda0 exp(X beta + gamma (X2^2 - 1)
  + delta (X1 - 1/2) X2) with gamma = delta = 2 (Setting 4) or 0 (Setting 5, where the
  Cox model holds), and Z = (X2^2, X1 X2).

The prediction rules are Cox models fitted once to an uncensored training cohort with
inputs (X, Z1) (rule 1) and (X, Z2) (rule 2); each predicts the median of its fitted
survival curve. The target beta_tau^* is the Cox fit to a large sample with follow-up
ending at tau, the median of T.

The random streams follow the research implementation exactly (seed offsets below), so a
given seed gives the same data, predictions and estimates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq, minimize

SEED = 20261020
COHORT_SIZE = 3500
LABELED_SIZES = (200, 500)
UNLABELED_SIZES = (1000, 3000)
CENSORING_LEVELS = (0.25, 0.5)
TRAIN_SIZE = 20_000
REFERENCE_SIZE = 1_000_000
REFERENCE_REPEATS = 4
TAU_QUANTILE = 0.5
CRITICAL_95 = 1.959963984540054

# Seed offsets: replicate r draws its cohort from SEED + r, its labelled/unlabelled split from
# SEED + SPLIT + r and its censoring times from SEED + CENSORING + r.
SPLIT, CENSORING = 1_000_000, 2_000_000
PL_REFERENCE, TRAINING, TAU, TAU_REFERENCE = 10_000_000, 20_000_000, 40_000_000, 50_000_000

COLUMNS = ("X1", "X2", "Z1", "Z2")
RULES = {"rule1": (0, 1, 2), "rule2": (0, 1, 3)}


@dataclass(frozen=True)
class DGP:
    design: str
    beta: tuple[float, float] = (1.0, 0.5)
    omitted_effect: tuple[float, float] = (0.7, 0.7)
    late_beta1: float = -1.0
    change_time: float = 2.0
    surrogate_sd: tuple[float, float] = (1.0, 1.0)
    surrogate_shift: tuple[float, float] = (0.0, 1.0)
    baseline_hazard: float = 0.1
    quadratic_effect: float = 2.0
    interaction_effect: float = 2.0

    def draw(self, n: int, seed: int) -> tuple[NDArray, NDArray, NDArray]:
        """Covariates X, prediction inputs Z and uncensored event times T."""

        rng = np.random.default_rng(seed)
        beta = np.asarray(self.beta, dtype=float)
        if self.design == "nonlinear":
            x1 = (rng.random(n) < 0.5).astype(float)
            x2 = rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), size=n)
            E = -np.log(np.maximum(rng.random(n), np.nextafter(0.0, 1.0)))
            X = np.column_stack((x1, x2))
            rate = self.baseline_hazard * np.exp(
                X @ beta + self.quadratic_effect * (x2 ** 2 - 1.0)
                + self.interaction_effect * (x1 - 0.5) * x2)
            return X, np.column_stack((x2 ** 2, x1 * x2)), E / rate
        X = np.column_stack(((rng.random(n) < 0.5).astype(float), rng.normal(size=n)))
        E = -np.log(np.maximum(rng.random(n), np.nextafter(0.0, 1.0)))
        if self.design == "omitted":
            Z = rng.normal(size=(n, 2))
            T = E / (self.baseline_hazard * np.exp(X @ beta + Z @ np.asarray(self.omitted_effect)))
            return X, Z, T
        early = self.baseline_hazard * np.exp(X @ beta)
        late_beta1 = beta[0] if self.design == "correct" else self.late_beta1
        late = early * np.exp((late_beta1 - beta[0]) * X[:, 0])
        mass = early * self.change_time
        T = np.where(E <= mass, E / early, self.change_time + (E - mass) / late)
        noise = rng.normal(size=(n, 2)) * np.asarray(self.surrogate_sd)
        Z = np.log(T)[:, None] + np.asarray(self.surrogate_shift) + noise
        return X, Z, T


SETTINGS = {
    "s1": DGP("correct", surrogate_sd=(0.5, 1.0)),
    "s2": DGP("time_varying", surrogate_sd=(0.5, 1.0)),
    "s3": DGP("omitted", omitted_effect=(2.0, 1.0)),
    "s4": DGP("nonlinear", quadratic_effect=2.0, interaction_effect=2.0),
    "s5": DGP("nonlinear", quadratic_effect=0.0, interaction_effect=0.0),
}
TITLES = {"s1": "Setting 1", "s2": "Setting 2", "s3": "Setting 3", "s4": "Setting 4",
          "s5": "Setting 5"}


# ---------------------------------------------------------------------------- large Cox fits

def fit_large_cox(X: NDArray, time: NDArray, event: NDArray) -> NDArray:
    """Breslow Cox fit for continuous times (no ties), vectorized for 10^6 subjects."""

    order = np.argsort(-time, kind="stable")
    sorted_event = np.asarray(event, dtype=bool)[order]
    sorted_X = np.asarray(X, dtype=float)[order]
    n = len(X)

    def objective(beta):
        eta = sorted_X @ beta
        log_risk_sum = np.logaddexp.accumulate(eta)
        weights = np.exp(eta - np.max(eta))
        risk_sum = np.cumsum(weights)
        risk_X_sum = np.cumsum(weights[:, None] * sorted_X, axis=0)
        risk_mean = risk_X_sum[sorted_event] / risk_sum[sorted_event, None]
        value = float(np.sum(log_risk_sum[sorted_event] - eta[sorted_event]) / n)
        return value, np.sum(risk_mean - sorted_X[sorted_event], axis=0) / n

    result = minimize(objective, np.zeros(X.shape[1]), method="BFGS", jac=True,
                      options={"gtol": 1e-8, "maxiter": 300})
    if np.linalg.norm(objective(result.x)[1]) > 1e-6:
        raise RuntimeError(f"reference Cox fit failed: {result.message}")
    return np.asarray(result.x, dtype=float)


def calibrate_censoring_rate(T: NDArray, fraction: float) -> float:
    """Exponential censoring hazard giving the requested censoring fraction."""

    def discrepancy(rate):
        return float(np.mean(-np.expm1(-rate * T)) - fraction)

    upper = 1.0
    while discrepancy(upper) < 0:
        upper *= 2.0
    return float(brentq(discrepancy, 0.0, upper))


def references(dgp: DGP, seed: int = SEED, size: int = REFERENCE_SIZE,
               repeats: int = REFERENCE_REPEATS) -> dict:
    """tau, beta_tau^*, the censoring hazards, and the partial-likelihood limits.

    The partial-likelihood limits use unlimited follow-up and censoring at 0%, 25% and 50%
    (Table 1 of the paper).
    """

    T_tau = dgp.draw(size, seed + TAU)[2]
    tau = float(np.quantile(T_tau, TAU_QUANTILE))
    stars = []
    for r in range(repeats):
        X, _, T = dgp.draw(size, seed + TAU_REFERENCE + r)
        stars.append(fit_large_cox(X, np.minimum(T, tau), (T <= tau).astype(np.int8)))
    stars = np.stack(stars)

    levels = (0.0, *CENSORING_LEVELS)
    base = seed + PL_REFERENCE
    first_X, _, first_T = dgp.draw(size, base)
    rates = {0.0: 0.0, **{c: calibrate_censoring_rate(first_T, c) for c in CENSORING_LEVELS}}
    limits = {c: [] for c in levels}
    for r in range(repeats):
        X, T = (first_X, first_T) if r == 0 else dgp.draw(size, base + r)[::2]
        u = np.maximum(np.random.default_rng(base + 1_000_000 + r).random(size),
                       np.nextafter(0.0, 1.0))
        for c in levels:
            if c == 0.0:
                limits[c].append(fit_large_cox(X, T, np.ones(size, dtype=np.int8)))
            else:
                C = -np.log(u) / rates[c]
                limits[c].append(fit_large_cox(X, np.minimum(T, C), (T <= C).astype(np.int8)))
    return {
        "tau": tau,
        "beta_tau_star": stars.mean(axis=0).tolist(),
        "beta_tau_star_mc_se": (stars.std(axis=0, ddof=1) / np.sqrt(repeats)).tolist(),
        "censoring_rate": {str(c): rates[c] for c in CENSORING_LEVELS},
        "pl_limit": {str(c): np.mean(limits[c], axis=0).tolist() for c in levels},
        "pl_limit_mc_se": {str(c): (np.std(limits[c], axis=0, ddof=1) / np.sqrt(repeats)).tolist()
                           for c in levels},
    }


# ---------------------------------------------------------------------------- prediction rules

@dataclass(frozen=True)
class CoxMedianRule:
    """A Cox model fitted to the training cohort; predicts the median of its survival curve.

    The Breslow cumulative baseline hazard H0 is interpolated linearly on the
    (log H0, log t) scale and extrapolated linearly beyond the training range.
    """

    columns: tuple[int, ...]
    beta: NDArray
    event_times: NDArray
    log_cumulative_hazard: NDArray

    def predict(self, features: NDArray) -> NDArray:
        target = np.log(np.log(2.0)) - features[:, self.columns] @ self.beta
        log_t, log_h = np.log(self.event_times), self.log_cumulative_hazard
        result = np.interp(target, log_h, log_t)
        k = min(max(1, len(log_t) // 100), len(log_t) - 1)
        lower = (log_t[k] - log_t[0]) / (log_h[k] - log_h[0])
        upper = (log_t[-1] - log_t[-1 - k]) / (log_h[-1] - log_h[-1 - k])
        below, above = target < log_h[0], target > log_h[-1]
        result[below] = log_t[0] + lower * (target[below] - log_h[0])
        result[above] = log_t[-1] + upper * (target[above] - log_h[-1])
        return np.exp(result)


def _breslow_log_cumulative_hazard(lp, time, event):
    order = np.argsort(time, kind="stable")
    sorted_time, sorted_event, sorted_lp = time[order], event[order].astype(bool), lp[order]
    log_risk = np.logaddexp.accumulate(sorted_lp[::-1])[::-1]
    unique_time, first = np.unique(sorted_time, return_index=True)
    events_at = np.add.reduceat(sorted_event.astype(float), first)
    keep = events_at > 0
    increments = np.exp(np.log(events_at[keep]) - log_risk[first][keep])
    return unique_time[keep], np.log(np.cumsum(increments))


def train_rules(dgp: DGP, seed: int = SEED, size: int = TRAIN_SIZE) -> dict[str, CoxMedianRule]:
    X, Z, T = dgp.draw(size, seed + TRAINING)
    features = np.column_stack((X, Z))
    event = np.ones(size, dtype=np.int8)
    rules = {}
    for name, columns in RULES.items():
        beta = fit_large_cox(features[:, columns], T, event)
        times, log_h = _breslow_log_cumulative_hazard(features[:, columns] @ beta, T, event)
        rules[name] = CoxMedianRule(columns, beta, times, log_h)
    return rules


# ---------------------------------------------------------------------------- replicates

@dataclass(frozen=True)
class Replicate:
    """One replicate cohort, its prediction matrix, and the labelled and unlabelled pools."""

    X: NDArray
    T: NDArray
    pred: NDArray            # (cohort, 2): predicted times of rules 1 and 2
    labeled: NDArray         # indices of the labelled subjects
    unlabeled_pool: NDArray  # indices; the first m form the unlabelled sample
    censor_uniform: NDArray  # one uniform per labelled subject


def draw_replicate(dgp: DGP, rules: dict[str, CoxMedianRule], replicate: int, n: int,
                   seed: int = SEED) -> Replicate:
    X, Z, T = dgp.draw(COHORT_SIZE, seed + replicate)
    order = np.random.default_rng(seed + SPLIT + replicate).permutation(COHORT_SIZE)
    u = np.maximum(np.random.default_rng(seed + CENSORING + replicate).random(n),
                   np.nextafter(0.0, 1.0))
    features = np.column_stack((X, Z))
    pred = np.column_stack([rules[name].predict(features) for name in RULES])
    return Replicate(X=X, T=T, pred=pred, labeled=order[:n],
                     unlabeled_pool=order[n:n + max(UNLABELED_SIZES)], censor_uniform=u)
