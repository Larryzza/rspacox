# Reproducing the paper

Code that reproduces the numerical results of the paper *Safe and robust prediction-powered
inference for Cox regression with right-censored data*. SRPP-Cox is fitted with the
`srppcox` package in this repository.

## Setup

```bash
cd paper
python -m pip install -e ../python
python -m pip install -r requirements.txt
```

## Simulations (Section 3 and Sections S7, S9 and S10 of the Supplementary Material)

```bash
WORKERS=8 ./run_simulations.sh
```

runs every setting and labelled sample size (2,000 replicates each), then writes the tables
and figures. The steps can also be run separately:

```bash
python simulation/run.py --setting s1 --n 500 --replicates 2000 --workers 8
python simulation/summarize.py
python simulation/figures.py
```

`run.py` resumes an interrupted run. For a quick check, `--replicates 20` gives the whole
pipeline in a few minutes; the numbers then differ from the paper only through Monte Carlo
error, and replicates 1-20 are identical to the first 20 of the full run.

| Output (`results/simulation/`) | Paper |
|---|---|
| `summary/table1.tex` | Table 1 |
| `figures/figure1_estimates.pdf` | Fig. 1 |
| `figures/figure2_coverage.pdf` | Fig. 2 |
| `figures/figure3_mse.pdf` | Fig. 3 |
| `summary/table_s1.tex` | Table S1 |
| `figures/figureS1_coverage_25.pdf`, `figures/figureS2_coverage_50.pdf` | Figs S1 and S2 |
| `summary/table_s2.tex`, `summary/table_s3.tex` | Tables S2 and S3 (Settings 4 and 5) |
| `figures/figureS3_setting4_estimates.pdf`, `figureS4_setting4_mse.pdf`, `figureS5_setting4_coverage.pdf` | Figs S3-S5 |
| `summary/root_vs_onestep.csv`, `summary/root_failures.csv` | Section S7, root of the estimating equation |
| `summary/metrics.csv` (all groups) | bias, coverage and standard errors quoted in the text |

`summary/metrics.csv` has one row per method group, setting, labelled size `n`, unlabelled
size `m`, censoring level and coefficient, with the mean estimate, bias over the empirical
standard deviation, mean squared error around beta_tau^* and its ratio to that of the
labelled-only estimator (the ratio reported in the paper), coverage of beta_tau^* by the 95%
Wald interval, and mean estimated standard error over the empirical standard deviation.

### Files

| File | Contents |
|---|---|
| `simulation/design.py` | settings, data-generating processes, prediction rules, reference values (tau, beta_tau^*, partial-likelihood limits) |
| `simulation/methods.py` | labelled-only and SRPP-Cox (one-step and root) |
| `simulation/run.py` | replicates for one setting and labelled size |
| `simulation/summarize.py` | metrics and tables |
| `simulation/figures.py` | figures |

Settings `s1`-`s5` are Settings 1-5 of the paper. Each replicate draws a cohort of 3,500
subjects, of which `n` are labelled and the first `m` of the rest unlabelled, at 25% and 50%
exponential censoring of the labelled subjects. The prediction rules are Cox models fitted
once to an uncensored training cohort of 20,000 subjects. The reference values use four
samples of 10^6 subjects; `results/simulation/references_<setting>.json` stores them, so they
are computed only once.

### Run time

On one core a replicate takes about 0.2 seconds (all methods, both unlabelled sizes and
censoring levels). The full run, ten setting-size combinations of 2,000 replicates, takes
about one core-hour, or ten minutes with 8 workers. Computing the reference values takes
a few minutes per setting the first time.

## Data analysis (Section 4)

To be added.
