# Reproducing the paper

Code that reproduces the numerical results of the paper *Robust and safe prediction-assisted
inference for Cox regression with right-censored data*. RSPA-Cox is fitted with the
`rspacox` package in this repository.

## Setup

```bash
cd paper
python -m pip install -e ../python
python -m pip install -r requirements.txt
```

## Simulations (Section 3 and Sections S7 and S8 of the Supplementary Material)

```bash
WORKERS=8 ./run_simulations.sh
```

runs every setting and labelled sample size (2,000 replicates each), then writes the tables
and figures. Every estimator, labelled-only and RSPA-Cox, weights by the inverse of the
censoring survival function estimated from a Cox model for the censoring time given X. The reference values (tau, beta_tau^*, the
censoring hazards and the partial-likelihood limits) are recomputed for each setting and
compared with the stored ones (`RECOMPUTE_REFERENCES=0` reuses them). The steps can also be
run separately:

```bash
python simulation/run.py --setting s1 --n 500 --replicates 2000 --workers 8 --recompute-references
python simulation/summarize.py
python simulation/figures.py
```

`run.py` resumes an interrupted run. For a quick check, `--replicates 20` gives the whole
pipeline in a few minutes; the numbers then differ from the paper only through Monte Carlo
error, and replicates 1-20 are identical to the first 20 of the full run. Each
`<setting>_n<n>.csv` has a `<setting>_n<n>.json` recording the censoring weights.

| Output (`results/simulation/`) | Paper |
|---|---|
| `summary/table1.tex` | Table S1 |
| `figures/figure1_distributions.pdf` | Fig. 1 (estimates, Settings 1-4) |
| `figures/figure2_mse_ratios.pdf` | Fig. 2 (mean squared error ratios) |
| `figures/figure3_coverage.pdf` | Fig. 3 (coverage, n = 200 and 500) |
| `summary/table_s1.tex` | Table S2 (Settings 1-4) |
| `figures/figureS1_coverage_25.pdf`, `figures/figureS2_coverage_50.pdf` | Figs S1 and S2 |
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
| `simulation/methods.py` | labelled-only and RSPA-Cox (one-step and root) |
| `simulation/run.py` | replicates for one setting and labelled size |
| `simulation/summarize.py` | metrics and tables |
| `simulation/figures.py` | figures |

Settings `s1`-`s4` are Settings 1-4 of the paper. Each replicate draws a cohort of 3,500
subjects, of which `n` are labelled and the first `m` of the rest unlabelled, at 25% and 50%
exponential censoring of the labelled subjects. The prediction rules are Cox models fitted
once to an uncensored training cohort of 20,000 subjects. The reference values use four
samples of 10^6 subjects; `results/simulation/references_<setting>.json` stores them, so they
are computed only once.

### Run time

With Cox censoring weights a replicate takes about 0.7 seconds of one core (all methods,
both unlabelled sizes and censoring levels). The full run, eight setting-size combinations
of 2,000 replicates, took about 15 minutes with 12 workers. Computing the reference values
takes a few minutes per setting the first time, or with `--recompute-references`.

## Data analysis (Section 4 and Sections S2.1, S7 and S9 of the Supplementary Material)

```bash
WORKERS=8 ./run_nhanes.sh
```

downloads the public NHANES files, builds the analysis pool, fits the Cox model for the
censoring time given X, runs the 500 random splits of the pool with censoring weights from that
model and the one-step estimator (the paper's analysis) and again with the root of the estimating
equation, and writes Table 1 and the comparison of the root with the one-step estimator. The steps
can also be run separately:

```bash
python nhanes/download.py
python nhanes/cohort.py
python nhanes/censoring.py
python nhanes/run.py --workers 8
python nhanes/run.py --workers 8 --solver root
python nhanes/summarize.py
```

`download.py` fetches from the CDC website, into `data/nhanes/raw/` (about 300 MB), the
examination, laboratory and questionnaire files of the 1999-2000 to 2017-2018 cycles, the 2019
public-use Linked Mortality Files, and the 2017-March 2020 and 2021-2023 files that give the
number of participants without linked outcomes. `cohort.py` writes the analysis pool to
`data/nhanes/cohort.csv` and prints its size (27,396 participants, 2,969 deaths within 10 years)
and the number of participants without linked outcomes (8,233).

X holds the five risk factors, age and sex. Each split labels a random 20% of the pool and masks
the outcomes of the rest. The estimators are the labelled-only estimator and RSPA-Cox with the
predictions of GPT-6 Luna, of gpt-4.1-nano and of both, based on participant characteristics, with
the predictions of Luna given the artificial surrogate T + sigma |e| for sigma = 10, 5 and 1, and with
each of these jointly with the predictions of Luna and gpt-4.1-nano.

| Output (`results/nhanes/`) | Paper |
|---|---|
| `censoring.csv` (and the printed likelihood ratio test) | censoring diagnostic, Section 4.2 |
| `table1.tex` | Table 1 |
| `metrics.csv` | bias, mean squared errors and their ratios, by method and coefficient |
| `root_vs_onestep.csv`, `metrics_root.csv` | Section S7, root of the estimating equation in the data analysis |

`root_vs_onestep.csv` gives, for every rule and coefficient, the mean squared error ratios of the
one-step and root estimators, the median and maximum over the splits of
|root - one-step| / (standard error of the one-step estimator), and the number of splits without a
root.

### Predictions of the language models

`nhanes/predictions/` holds the predictions used in the paper: the probabilities of death within
2, 4, 6, 8 and 12 years of every participant of the pool (`SEQN` is the NHANES participant
identifier) from GPT-6 Luna (`luna.csv`), gpt-4.1-nano (`nano.csv`) and GPT-6 Luna given the
artificial surrogate for sigma = 1, 5 and 10 (`luna_surrogate_<sigma>.csv`). They can be requested
again with an OpenRouter key:

```bash
python nhanes/llm.py preview                      # the request for one participant
OPENROUTER_API_KEY=... python nhanes/llm.py query --model openai/gpt-6-luna
python nhanes/llm.py parse --model openai/gpt-6-luna --output luna.csv
# gpt-4.1-nano: --model openai/gpt-4.1-nano; the artificial surrogate: add --surrogate-sd 1 (or 5, 10)
```

The surrogate adds to the request T + sigma |e| and the vital status, where T is the observed
follow-up time and e a standard normal variable drawn once per participant, so that every sigma
scales the same draws. Replies at temperature 0 still vary between runs and as the models are
updated, so new predictions differ somewhat from those of the paper.

### Files

| File | Contents |
|---|---|
| `nhanes/download.py` | public NHANES files |
| `nhanes/cohort.py` | analysis pool: covariates, harmonization across cycles, outcome |
| `nhanes/llm.py` | prompts, requests to the language models, parsing of the replies |
| `nhanes/censoring.py` | Cox model for the censoring time given X (Sections 4.2 and S2.1) |
| `nhanes/run.py` | auxiliary event times from the predictions; splits and fits |
| `nhanes/summarize.py` | metrics, Table 1 and the root comparison |

A split takes about one second on one core for all estimators, so each solver takes about ten
minutes with one core.

The analysis uses the public-use NHANES files and Linked Mortality Files of the National Center
for Health Statistics, whose data use restrictions forbid any attempt to identify participants.
