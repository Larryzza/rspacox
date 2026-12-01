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

## Data analysis (Section 4 and Section S11 of the Supplementary Material)

```bash
WORKERS=8 ./run_nhanes.sh
```

downloads the public NHANES files, builds the analysis pool, runs the 500 splits of Analyses A
and B and writes Table 2. The steps can also be run separately:

```bash
python nhanes/download.py
python nhanes/cohort.py
python nhanes/run.py --analysis A --workers 8
python nhanes/run.py --analysis B --workers 8
python nhanes/summarize.py
```

`download.py` fetches from the CDC website, into `data/nhanes/raw/` (about 300 MB), the
examination, laboratory and questionnaire files of the 1999-2000 to 2017-2018 cycles, the 2019
public-use Linked Mortality Files, and the 2017-March 2020 and 2021-2023 files that give the
number of participants without linked outcomes. `cohort.py` writes the analysis pool to
`data/nhanes/cohort.csv` and prints its size (27,396 participants, 2,969 deaths within 10 years)
and the number of participants without linked outcomes (8,233).

| Output (`results/nhanes/`) | Paper |
|---|---|
| `table2.tex` | Table 2 |
| `metrics.csv` | bias, mean squared errors and their ratios, by coefficient |

### Predictions of the language models

`nhanes/predictions/` holds the predictions used in the paper: the probabilities of death within
2, 4, 6, 8 and 12 years of every participant of the pool (`SEQN` is the NHANES participant
identifier) from GPT-6 Luna (`luna.csv`), gpt-4.1-nano (`nano.csv`) and GPT-6 Luna given the
observed outcome (`luna_outcome.csv`). They can be requested again with an OpenRouter key:

```bash
python nhanes/llm.py preview                      # the request for one participant
OPENROUTER_API_KEY=... python nhanes/llm.py query --model openai/gpt-6-luna
python nhanes/llm.py parse --model openai/gpt-6-luna --output luna.csv
# gpt-4.1-nano: --model openai/gpt-4.1-nano; the outcome-informed rule: add --outcome
```

Replies at temperature 0 still vary between runs and as the models are updated, so new
predictions differ somewhat from those of the paper.

### Files

| File | Contents |
|---|---|
| `nhanes/download.py` | public NHANES files |
| `nhanes/cohort.py` | analysis pool: covariates, harmonization across cycles, outcome |
| `nhanes/llm.py` | prompts, requests to the language models, parsing of the replies |
| `nhanes/run.py` | auxiliary event times from the predictions; splits and fits |
| `nhanes/summarize.py` | metrics and Table 2 |

A split takes about 0.6 seconds on one core, so both analyses take about ten minutes.

The analysis uses the public-use NHANES files and Linked Mortality Files of the National Center
for Health Statistics, whose data use restrictions forbid any attempt to identify participants.
