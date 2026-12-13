"""Input handling and validation."""

from __future__ import annotations

import numpy as np
import pytest

from rspacox import rspacox


def _data(n=120, m=300, seed=1):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n + m, 2))
    T = rng.exponential(1 / (0.2 * np.exp(X @ [0.5, -0.3])))
    C = rng.uniform(1, 12, size=n + m)
    pred = T * np.exp(rng.normal(scale=0.5, size=n + m))
    return {"X": X[:n], "time": np.minimum(T, C)[:n], "event": (T <= C)[:n].astype(int),
            "pred": pred[:n], "X_unlabeled": X[n:], "pred_unlabeled": pred[n:]}


def test_one_dimensional_prediction_and_summary():
    fit = rspacox(**_data(), tau=4.0)
    assert fit.coef.shape == (2,) and fit.vcov.shape == (2, 2)
    assert fit.n_blackboxes == 1 and not fit.crossfit and fit.folds is None
    assert fit.names == ("x1", "x2")
    assert fit.confint().shape == (2, 2)
    assert "RSPA-Cox" in fit.summary()


def test_crossfit_with_seed_is_reproducible():
    a = rspacox(**_data(), tau=4.0, crossfit=True, n_folds=3, seed=7)
    b = rspacox(**_data(), tau=4.0, crossfit=True, n_folds=3, seed=7)
    np.testing.assert_array_equal(a.folds, b.folds)
    np.testing.assert_array_equal(a.coef, b.coef)
    assert a.n_folds == 3 and len(a.fold_weight_matrices) == 3


def test_pandas_column_names():
    pd = pytest.importorskip("pandas")
    d = _data()
    d["X"] = pd.DataFrame(d["X"], columns=["age", "bmi"])
    assert rspacox(**d, tau=4.0).names == ("age", "bmi")


@pytest.mark.parametrize("change, message", [
    (lambda d: d.update(pred=-d["pred"]), "positive"),
    (lambda d: d.update(X_unlabeled=d["X_unlabeled"][:, :1]), "columns"),
    (lambda d: d.update(pred_unlabeled=np.column_stack([d["pred_unlabeled"]] * 2)), "black boxes"),
    (lambda d: d.update(event=d["event"] * 2), "0 or 1"),
    (lambda d: d.update(time=d["time"][:-1]), "time"),
])
def test_invalid_inputs(change, message):
    d = _data()
    change(d)
    with pytest.raises(ValueError, match=message):
        rspacox(**d, tau=4.0)


def test_infinite_predicted_times():
    d = _data()
    tau = 4.0
    beyond = {key: np.where(d[key] > tau, 1e6, d[key]) for key in ("pred", "pred_unlabeled")}
    never = {key: np.where(d[key] > tau, np.inf, d[key]) for key in ("pred", "pred_unlabeled")}
    a = rspacox(**{**d, **beyond}, tau=tau)
    b = rspacox(**{**d, **never}, tau=tau)
    np.testing.assert_allclose(b.coef, a.coef, rtol=1e-12)
    np.testing.assert_allclose(b.vcov, a.vcov, rtol=1e-10)


@pytest.mark.parametrize("bad", [np.nan, -np.inf, 0.0, -1.0])
def test_predicted_times_must_be_positive_times(bad):
    d = _data()
    d["pred_unlabeled"] = d["pred_unlabeled"].copy()
    d["pred_unlabeled"][3] = bad
    with pytest.raises(ValueError, match="risk scores and linear predictors"):
        rspacox(**d, tau=4.0)


def test_invalid_options():
    d = _data()
    with pytest.raises(ValueError, match="tau"):
        rspacox(**d, tau=float("inf"))
    with pytest.raises(ValueError, match="solver"):
        rspacox(**d, tau=4.0, solver="newton")
    with pytest.raises(ValueError, match="crossfit=True"):
        rspacox(**d, tau=4.0, folds=np.ones(120, dtype=int))
    with pytest.raises(ValueError, match="n_folds"):
        rspacox(**d, tau=4.0, crossfit=True, n_folds=1)
