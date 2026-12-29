# rspacox

[![CI](https://github.com/Larryzza/rspacox/actions/workflows/ci.yml/badge.svg)](https://github.com/Larryzza/rspacox/actions/workflows/ci.yml)
[![arXiv](https://img.shields.io/badge/arXiv-2612.25481-b31b1b.svg)](https://arxiv.org/abs/2612.25481)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Use predictions from machine learning models or LLMs in Cox regression, without assuming that
they are accurate.**

In many studies, outcomes are verified for only some patients, while a model can predict event
times for everyone. `rspacox` combines the two. It implements RSPA-Cox (robust and safe
prediction-assisted Cox regression) in Python and R.

- **Robust.** Inference remains valid when the Cox model is misspecified. The target is a Cox
  projection over a prespecified time window that does not depend on the censoring distribution.
- **Safe.** The estimator is asymptotically at least as efficient as the analysis of verified
  outcomes alone, whatever the quality of the predictions.
- **Model-agnostic.** Predictions can come from any black box, or from several at once.

## Install

Python (3.10 or later):

```bash
pip install "git+https://github.com/Larryzza/rspacox.git#subdirectory=python"
```

R (4.1 or later):

```r
remotes::install_github("Larryzza/rspacox", subdir = "r")
```

## Quick start

Here 300 patients have verified outcomes and 1,500 do not. The event time depends on `x1`, `x2`
and a prognostic variable `z` that is not in the Cox model of interest. The predictions use `z`,
which is where the gain in precision comes from.

### Python

```python
import numpy as np
from rspacox import rspacox

rng = np.random.default_rng(2026)

def simulate(n):
    X = np.column_stack([rng.normal(size=n), rng.binomial(1, 0.5, size=n)])
    z = rng.normal(size=n)
    risk = 0.05 * np.exp(0.5 * X[:, 0] - 0.5 * X[:, 1] + 1.5 * z)
    event_time, censoring = rng.exponential(1 / risk), rng.uniform(2, 15, size=n)
    pred = np.log(2) / risk  # stands in for the output of an externally trained model
    return X, np.minimum(event_time, censoring), event_time <= censoring, pred

X, time, event, pred = simulate(300)            # verified outcomes
X_unlabeled, _, _, pred_unlabeled = simulate(1500)  # covariates and predictions only

fit = rspacox(X, time, event, pred, X_unlabeled, pred_unlabeled, tau=5.0)
print(fit.summary())
```

```text
RSPA-Cox (IPCW Cox truncated at tau = 5; censoring weights: Kaplan-Meier; no cross-fitting; solver one_step)
labeled n = 300 (86 events by tau), unlabeled m = 1500, black boxes K = 1

               coef         se        z          p     se_sup   ratio
x1           0.4117     0.0782     5.26   1.42e-07     0.1014   0.771
x2          -0.8846     0.1947    -4.54   5.52e-06     0.2288   0.851
```

`se_sup` is the standard error from verified outcomes alone, and `ratio` is `se / se_sup`. The gain
varies from sample to sample. Over 300 other random seeds, the ratio averaged 0.87 for both
coefficients.

### R

```r
library(rspacox)
library(survival)
set.seed(2026)

simulate_data <- function(n) {
  x1 <- rnorm(n); x2 <- rbinom(n, 1, 0.5); z <- rnorm(n)
  risk <- 0.05 * exp(0.5 * x1 - 0.5 * x2 + 1.5 * z)
  event_time <- rexp(n, risk); censoring <- runif(n, 2, 15)
  data.frame(time = pmin(event_time, censoring), status = as.integer(event_time <= censoring),
             x1, x2, pred = log(2) / risk)
}

labeled <- simulate_data(300)
unlabeled <- simulate_data(1500)[c("x1", "x2", "pred")]

fit <- rspacox(Surv(time, status) ~ x1 + x2, data = labeled, unlabeled = unlabeled,
               pred = "pred", tau = 5)
summary(fit)
```

For a full example that starts from training a prediction model, see the
[Python notebook](python/examples/getting_started.ipynb) or the
[R vignette](r/vignettes/rspacox.Rmd).

## Before you use it

- **Keep predictions separate from outcomes.** The prediction model must not have used the
  outcomes of the patients in the analysis.
- **Verify a random subset.** Patients with and without verified outcomes should come from the
  same population.
- **Supply predicted times, not risk scores.** Larger values mean a later event, and `inf` means
  no event is expected. Only the ordering and whether a time falls before `tau` are used.
- **Choose `tau` within follow-up.** If censoring depends on the covariates, use
  `censoring="cox"`.

The [Python](python/README.md) and [R](r/README.md) guides describe the other options, including
cross-fitting and combining several prediction models.

## What to expect

The gain depends on how much the predictions add beyond the covariates already in the model. In
the paper's NHANES analysis of 10-year mortality, predictions that two LLMs made from participant
characteristics brought little improvement. The mean squared error from verified outcomes alone was
1.01 to 1.03 times that of RSPA-Cox (median across coefficients). When one LLM was also given
simulated surrogates of the outcome, this ratio rose from 1.16 to 1.44 as the surrogates became
more informative.

## Reproducibility

- The Python and R packages are tested against the same [reference results](shared/reference),
  and the tests run on every push.
- [`paper/`](paper) contains the code, the stored LLM predictions and the results for the
  simulations and the NHANES analysis.

| Folder | Contents |
|---|---|
| [`python/`](python) | Python package, tests and example notebook |
| [`r/`](r) | R package, tests and vignette |
| [`shared/reference/`](shared/reference) | Simulated datasets and results that both packages must reproduce |
| [`paper/`](paper) | Code and results for the paper |

## Citation

Zhuang, Z., Zhao, J. and Li, G. (2026). Robust and safe prediction-assisted inference for Cox
regression with right-censored data. [arXiv:2612.25481](https://arxiv.org/abs/2612.25481).

```bibtex
@misc{zhuang2026rspacox,
  title         = {Robust and safe prediction-assisted inference for {Cox} regression with right-censored data},
  author        = {Zhuang, Zian and Zhao, Jiwei and Li, Gang},
  year          = {2026},
  eprint        = {2612.25481},
  archivePrefix = {arXiv}
}
```

## License

[MIT](LICENSE). Questions and bug reports are welcome in the
[issue tracker](https://github.com/Larryzza/rspacox/issues).
