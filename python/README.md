# rspacox (Python)

Robust and safe prediction-assisted inference for the Cox model (RSPA-Cox). Labeled
subjects have follow-up and events; unlabeled subjects have covariates only. Both have
predicted event times from one or more black boxes (machine learning models or LLMs).
The working Cox model is fitted to the labeled data with an IPCW score truncated at `tau`,
and the predictions on both samples are used to reduce its variance.

## Install

```bash
pip install "git+https://github.com/Larryzza/rspacox.git#subdirectory=python"
```

## Example

```python
from rspacox import rspacox

fit = rspacox(
    X, time, event, pred,           # labeled: covariates, follow-up, event (0/1), predicted times
    X_unlabeled, pred_unlabeled,    # unlabeled: covariates, predicted times
    tau=10.0,
)
print(fit.summary())
fit.coef, fit.se, fit.vcov, fit.confint()
fit.supervised.coef, fit.se_ratio   # labeled-only fit, and SE relative to it
```

`pred` is one column per black box, on the time scale of `time`. The predictions must not
use the outcomes of the labeled or unlabeled subjects (train them on other data). Only the
ordering of the predicted times and whether they fall before `tau` enter the estimator.
Predicted times must be larger for a later event, with `inf` when no event is expected:
convert risk scores or linear predictors to times first.

Options: `crossfit=True` (with `n_folds`, `seed`, or `folds`) estimates the weight applied
to each labeled fold without that fold; `solver="root"` solves the estimating equation
instead of taking one Newton step from the labeled-only estimate; `censoring="cox"` takes
the censoring weights from a Cox model for the censoring time given `X` instead of the
reverse Kaplan-Meier estimator (`censoring="km"`, the default), for censoring that depends
on the covariates. It requires the censoring time to be independent of the event time given
`X`, and the variance accounts for estimating the censoring model.

A worked example with simulated data, from training a prediction model to reading the output,
is in [`examples/getting_started.ipynb`](examples/getting_started.ipynb).

## Tests

```bash
python -m pytest
```

The tests compare every fit with the reference results in `../shared/reference`.
