reference_dir <- function() {
  testthat::test_path("..", "..", "..", "shared", "reference")
}

skip_without_reference <- function() {
  testthat::skip_if_not(dir.exists(reference_dir()), "shared/reference not available")
  testthat::skip_if_not_installed("jsonlite")
}

as_matrix_rows <- function(x) {
  # A JSON list of rows (or a vector, for one row) as a numeric matrix.
  if (is.list(x)) do.call(rbind, lapply(x, unlist)) else matrix(unlist(x), nrow = 1)
}

load_reference <- function(name) {
  dir <- reference_dir()
  ref <- jsonlite::fromJSON(file.path(dir, paste0(name, "_results.json")),
                            simplifyVector = FALSE)
  lab <- utils::read.csv(file.path(dir, paste0(name, "_labeled.csv")))
  unl <- utils::read.csv(file.path(dir, paste0(name, "_unlabeled.csv")))
  xs <- unlist(ref$x_names)
  ps <- unlist(ref$pred_names)
  list(
    ref = ref, labeled = lab, unlabeled = unl, x_names = xs, pred_names = ps,
    data = list(X = as.matrix(lab[, xs, drop = FALSE]), time = lab$time, event = lab$status,
                pred = as.matrix(lab[, ps, drop = FALSE]),
                X_unlabeled = as.matrix(unl[, xs, drop = FALSE]),
                pred_unlabeled = as.matrix(unl[, ps, drop = FALSE])),
    folds = lab$fold
  )
}

reference_block <- function(r, censoring = "km") {
  if (censoring == "km") r$ref else r$ref$censoring_cox
}

fit_case <- function(r, case, censoring = "km") {
  spec <- reference_block(r, censoring)$cases[[case]]
  args <- c(r$data, list(tau = r$ref$tau, censoring = censoring, crossfit = spec$crossfit,
                         folds = if (spec$crossfit) r$folds else NULL, solver = spec$solver))
  do.call(srppcox_fit, args)
}

expect_close <- function(actual, expected, rtol, atol = 1e-10) {
  actual <- unname(as.matrix(actual))
  expected <- unname(as.matrix(expected))
  if (!identical(dim(actual), dim(expected))) expected <- matrix(expected, nrow(actual))
  diff <- abs(actual - expected)
  testthat::expect_true(all(diff <= atol + rtol * abs(expected)),
                        info = sprintf("max abs diff %.3e", max(diff)))
}

DATASETS <- c("basic", "two_boxes_ties", "small", "dependent_censoring")
CENSORING <- c("km", "cox")
CASES <- c("nocf_one_step", "nocf_root", "cf5_one_step", "cf5_root")
