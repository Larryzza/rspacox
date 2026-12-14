# Reference results

Results of the research implementation (`cox_sada`, not part of this repository) that the Python
and R packages must reproduce. The data are simulated.

## Datasets

| name | n labeled | n unlabeled | p | K | tau | notes |
|---|---|---|---|---|---|---|
| `basic` | 300 | 1200 | 2 | 1 | 5 | continuous times, censoring partly before tau |
| `two_boxes_ties` | 200 | 600 | 3 | 2 | 4 | misspecified working model; tied observed times (0.1 grid) and tied predicted times (0.25 grid) |
| `small` | 60 | 150 | 1 | 1 | 3 | small sample |
| `dependent_censoring` | 400 | 1200 | 2 | 2 | 5 | misspecified working model; censoring hazard depends on X |

## Files

- `<name>_labeled.csv`: `id, time, status, x1..xp, pred1..predK, fold`. `fold` (1..5) is the
  cross-fitting partition used by the `cf5_*` cases.
- `<name>_unlabeled.csv`: `id, x1..xp, pred1..predK`.
- `<name>_results.json`:
  - `supervised`: labeled-only IPCW-tau Cox (`coef`, `vcov`, `se`);
  - `components_at_supervised`: target score and derivative, and the pseudo scores
    (truncated at tau) of the labeled and unlabeled samples, all at the supervised estimate;
  - `cases`: `nocf_one_step`, `nocf_root`, `cf5_one_step`, `cf5_root`, each with `coef`, `vcov`,
    `se`, `residual_norm`, the averaged `weight_matrix` (p x Kp), and per fold
    `fold_weight_matrices`, `fold_plugin_beta`, `fold_sigma_a`, `fold_gamma`;
  - `censoring_cox`: `supervised`, `components_at_supervised` (target score and derivative) and
    the four `cases` with censoring weights from a Cox model for the censoring time given X
    (`censoring = "cox"`); the top-level fits use reverse Kaplan-Meier weights;
  - `provenance`: research-code commit and a SHA-256 of its `scores/`, `estimators/`, `weighting/`.

Matrices are lists of rows. Rows of the CSV files are in the order the estimator used.

## Tolerances

- `supervised`, `components_at_supervised`, and the `*_one_step` cases are closed-form given the
  data and folds: match to about 1e-8.
- `*_root` cases depend on the root finder: match to about 1e-6.
