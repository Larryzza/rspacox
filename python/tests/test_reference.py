"""Agreement with the reference results in shared/reference (research implementation)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from srppcox import srppcox
from srppcox._censoring import cox_ipcw_derivative, cox_ipcw_score
from srppcox._scores import ipcw_derivative, ipcw_score, pseudo_score

REFERENCE = Path(__file__).resolve().parents[2] / "shared" / "reference"
DATASETS = ("basic", "two_boxes_ties", "small", "dependent_censoring")
CENSORING = ("km", "cox")
CASES = ("nocf_one_step", "nocf_root", "cf5_one_step", "cf5_root")
CLOSED_FORM = dict(rtol=1e-8, atol=1e-10)
ROOT = dict(rtol=1e-6, atol=1e-8)


def _read_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    return {key: np.array([float(row[key]) for row in rows]) for key in rows[0]}


def _load(name: str):
    ref = json.loads((REFERENCE / f"{name}_results.json").read_text())
    lab = _read_csv(REFERENCE / f"{name}_labeled.csv")
    unl = _read_csv(REFERENCE / f"{name}_unlabeled.csv")
    xs, ps = ref["x_names"], ref["pred_names"]
    data = {
        "X": np.column_stack([lab[c] for c in xs]),
        "time": lab["time"],
        "event": lab["status"].astype(int),
        "pred": np.column_stack([lab[c] for c in ps]),
        "X_unlabeled": np.column_stack([unl[c] for c in xs]),
        "pred_unlabeled": np.column_stack([unl[c] for c in ps]),
    }
    return ref, data, lab["fold"].astype(int)


@pytest.fixture(scope="module", params=DATASETS)
def reference(request):
    return _load(request.param)


def _block(ref, censoring):
    """The reference fits with Kaplan-Meier (top level) or Cox-model censoring weights."""

    return ref if censoring == "km" else ref["censoring_cox"]


def _fit(ref, data, folds, case, censoring="km"):
    spec = _block(ref, censoring)["cases"][case]
    return srppcox(**data, tau=ref["tau"], censoring=censoring, crossfit=spec["crossfit"],
                   folds=folds if spec["crossfit"] else None, solver=spec["solver"])


@pytest.mark.parametrize("censoring", CENSORING)
@pytest.mark.parametrize("case", CASES)
def test_estimates(reference, case, censoring):
    ref, data, folds = reference
    spec = _block(ref, censoring)["cases"][case]
    fit = _fit(ref, data, folds, case, censoring)
    tol = ROOT if spec["solver"] == "root" else CLOSED_FORM
    assert fit.converged
    np.testing.assert_allclose(fit.coef, spec["coef"], **tol)
    np.testing.assert_allclose(fit.vcov, spec["vcov"], **tol)
    np.testing.assert_allclose(fit.se, spec["se"], **tol)
    np.testing.assert_allclose(fit.weight_matrix, spec["weight_matrix"], **CLOSED_FORM)
    detail = fit._detail
    for f in range(spec["n_folds"]):
        np.testing.assert_allclose(fit.fold_weight_matrices[f], spec["fold_weight_matrices"][f],
                                   **CLOSED_FORM)
        np.testing.assert_allclose(detail["fold_plugin_beta"][f], spec["fold_plugin_beta"][f],
                                   **CLOSED_FORM)
        np.testing.assert_allclose(detail["fold_sigma_a"][f], spec["fold_sigma_a"][f],
                                   **CLOSED_FORM)
        np.testing.assert_allclose(detail["fold_gamma"][f], spec["fold_gamma"][f], **CLOSED_FORM)


@pytest.mark.parametrize("censoring", CENSORING)
def test_supervised(reference, censoring):
    ref, data, folds = reference
    block = _block(ref, censoring)
    fit = _fit(ref, data, folds, "nocf_one_step", censoring)
    np.testing.assert_allclose(fit.supervised.coef, block["supervised"]["coef"], **CLOSED_FORM)
    np.testing.assert_allclose(fit.supervised.vcov, block["supervised"]["vcov"], **CLOSED_FORM)
    assert fit.n_events_tau == ref["n_events_tau_labeled"]
    assert fit.censoring == censoring


def test_cox_target_components_at_supervised(reference):
    ref, data, _ = reference
    comp = ref["censoring_cox"]["components_at_supervised"]
    beta = np.asarray(comp["beta"])
    X, time, event = data["X"], data["time"], data["event"].astype(bool)
    np.testing.assert_allclose(cox_ipcw_score(X, time, event, beta, ref["tau"]), comp["target_score"],
                               rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(cox_ipcw_derivative(X, time, event, beta, ref["tau"]),
                               comp["target_derivative"], **CLOSED_FORM)


def test_censoring_argument_is_checked(reference):
    ref, data, _ = reference
    with pytest.raises(ValueError, match="censoring"):
        srppcox(**data, tau=ref["tau"], censoring="weibull")


def test_components_at_supervised(reference):
    ref, data, _ = reference
    comp = ref["components_at_supervised"]
    beta = np.asarray(comp["beta"])
    X, time, event = data["X"], data["time"], data["event"].astype(bool)
    tau = ref["tau"]
    np.testing.assert_allclose(ipcw_score(X, time, event, beta, tau), comp["target_score"],
                               rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(ipcw_derivative(X, time, event, beta, tau),
                               comp["target_derivative"], **CLOSED_FORM)
    for k in range(data["pred"].shape[1]):
        np.testing.assert_allclose(pseudo_score(X, data["pred"][:, k], beta, tau),
                                   comp["pseudo_score_labeled"][k], **CLOSED_FORM)
        np.testing.assert_allclose(
            pseudo_score(data["X_unlabeled"], data["pred_unlabeled"][:, k], beta, tau),
            comp["pseudo_score_unlabeled"][k], **CLOSED_FORM)


def test_seed_reproduces_reference_folds(reference):
    ref, data, folds = reference
    fit = srppcox(**data, tau=ref["tau"], crossfit=True, n_folds=5, seed=ref["fold_seed"])
    np.testing.assert_array_equal(fit.folds, folds)
    np.testing.assert_allclose(fit.coef, ref["cases"]["cf5_one_step"]["coef"], **CLOSED_FORM)


def test_root_solves_equation(reference):
    ref, data, folds = reference
    fit = _fit(ref, data, folds, "cf5_root")
    assert fit.residual_norm < 1e-6
