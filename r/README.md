# rspacox (R)

Robust and safe prediction-assisted inference for the Cox model (RSPA-Cox). Labeled
subjects have follow-up and events; unlabeled subjects have covariates only. Both have
predicted event times from one or more black boxes (machine learning models or LLMs).
The working Cox model is fitted to the labeled data with an IPCW score truncated at `tau`,
and the predictions on both samples are used to reduce its variance.

## Install

```r
remotes::install_github("Larryzza/rspacox", subdir = "r")
```

## Example

```r
library(rspacox)
fit <- rspacox(Surv(time, status) ~ x1 + x2, data = labeled, unlabeled = unlabeled,
               pred = c("pred_rsf", "pred_xgb"), tau = 10)
summary(fit)
coef(fit); vcov(fit); confint(fit)
fit$supervised   # labeled-only fit
```

Each `pred` column holds one black box's predicted event times, on the time scale of
`time`. The predictions must not use the outcomes of the labeled or unlabeled subjects
(train them on other data). Only the ordering of the predicted times and whether they fall
before `tau` enter the estimator. Predicted times must be larger for a later event, with
`Inf` when no event is expected: convert risk scores or linear predictors to times first.

Options: `crossfit = TRUE` (with `n_folds`, `seed`, or `folds`) estimates the weight
applied to each labeled fold without that fold; `solver = "root"` solves the estimating
equation instead of taking one Newton step from the labeled-only estimate;
`censoring = "cox"` takes the censoring weights from a Cox model for the censoring time
given the covariates instead of the reverse Kaplan-Meier estimator (`censoring = "km"`, the
default), for censoring that depends on the covariates. It requires the censoring time to be
independent of the event time given the covariates, and the variance accounts for
estimating the censoring model.
`rspacox_fit()` takes matrices, with the arguments of the Python function.

A worked example with simulated data, from training a prediction model to reading the output,
is in the vignette ([`vignettes/rspacox.Rmd`](vignettes/rspacox.Rmd);
`vignette("rspacox", package = "rspacox")` once installed with
`remotes::install_github(..., build_vignettes = TRUE)`).

## Tests

```r
devtools::test()
```

From the source tree, the tests compare every fit with the reference results in
`../shared/reference`; `R CMD check` on the built package skips those comparisons.
