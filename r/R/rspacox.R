#' RSPA-Cox: prediction-assisted inference for the Cox model
#'
#' Fits the working Cox model to labeled data with the inverse-probability-of-censoring
#' weighted (IPCW) Cox score truncated at `tau`, and uses predicted event times on the
#' labeled and unlabeled samples to reduce its variance.
#'
#' Each column named in `pred` holds the predicted event times of one black box (a
#' machine learning model or a large language model), on the time scale of the outcome:
#' positive, larger for a later event, and `Inf` when no event is expected. Only the
#' ordering of the predicted times and whether they fall before `tau` enter the
#' estimator, so risk scores and linear predictors, which order subjects the other way,
#' must be converted to times first. The predictions must not use the outcomes of the
#' labeled or unlabeled subjects; train them on other data.
#'
#' @param formula A formula with a [survival::Surv()] response, e.g.
#'   `Surv(time, status) ~ x1 + x2`. Right-censored data only; no intercept is fitted.
#' @param data Labeled data frame: the variables in `formula` and the `pred` columns.
#' @param unlabeled Unlabeled data frame: the covariates in `formula` and the `pred` columns.
#' @param pred Names of the predicted-time columns, one per black box.
#' @param tau Truncation time: events and pseudo events after `tau` are not counted.
#' @param censoring How the inverse probability of censoring weights are estimated: `"km"`
#'   (reverse Kaplan-Meier, for censoring independent of the event time and of the
#'   covariates) or `"cox"` (a Cox model for the censoring time given the covariates, for
#'   censoring that depends on them; requires the censoring time to be independent of the
#'   event time given the covariates). With `"cox"` the risk sets are weighted as well and
#'   the variance accounts for estimating the censoring model.
#' @param crossfit Estimate the weight applied to each labeled fold without that fold.
#' @param n_folds Number of random folds when `crossfit = TRUE` and `folds` is `NULL`.
#' @param folds Optional fold labels, one per labeled subject (`crossfit = TRUE` only).
#' @param seed Optional seed for the random folds; the global random state is restored.
#' @param solver `"one_step"` (one Newton step from the labeled-only estimate) or
#'   `"root"` (the root of the estimating equation).
#' @param control Output of [rspacox_control()].
#'
#' @return An object of class `"rspacox"`, with methods `print`, `summary`, `coef`,
#'   `vcov`, `confint`, and `nobs`. Its `supervised` element holds the labeled-only fit.
#' @seealso [rspacox_fit()] for the matrix interface.
#' @examples
#' set.seed(1)
#' n <- 200; m <- 600
#' x <- matrix(rnorm(2 * (n + m)), ncol = 2)
#' t_event <- rexp(n + m, 0.2 * exp(x %*% c(0.5, -0.3)))
#' t_cens <- runif(n + m, 1, 12)
#' pred <- t_event * exp(rnorm(n + m, sd = 0.5))
#' all <- data.frame(time = pmin(t_event, t_cens), status = as.integer(t_event <= t_cens),
#'                   x1 = x[, 1], x2 = x[, 2], pred = pred)
#' fit <- rspacox(survival::Surv(time, status) ~ x1 + x2, data = all[1:n, ],
#'                unlabeled = all[-(1:n), ], pred = "pred", tau = 4)
#' summary(fit)
#' @export
rspacox <- function(formula, data, unlabeled, pred, tau, censoring = c("km", "cox"),
                    crossfit = FALSE, n_folds = 5L, folds = NULL, seed = NULL,
                    solver = c("one_step", "root"), control = rspacox_control()) {
  call <- match.call()
  solver <- match.arg(solver)
  censoring <- match.arg(censoring)
  mf <- stats::model.frame(formula, data = data, na.action = stats::na.pass)
  y <- stats::model.response(mf)
  if (!inherits(y, "Surv") || attr(y, "type") != "right") {
    stop("the response must be a right-censored survival::Surv object", call. = FALSE)
  }
  terms <- stats::terms(mf)
  X <- stats::model.matrix(terms, mf)
  contrasts <- attr(X, "contrasts")
  X <- X[, colnames(X) != "(Intercept)", drop = FALSE]
  xlev <- stats::.getXlevels(terms, mf)
  mf_u <- stats::model.frame(stats::delete.response(terms), data = unlabeled,
                             na.action = stats::na.pass, xlev = xlev)
  X_u <- stats::model.matrix(stats::delete.response(terms), mf_u, contrasts.arg = contrasts)
  X_u <- X_u[, colnames(X), drop = FALSE]
  if (!is.character(pred) || length(pred) < 1) {
    stop("pred must name one or more predicted-time columns", call. = FALSE)
  }
  for (name in pred) {
    if (!name %in% names(data)) stop(sprintf("data has no column '%s'", name), call. = FALSE)
    if (!name %in% names(unlabeled)) {
      stop(sprintf("unlabeled has no column '%s'", name), call. = FALSE)
    }
  }
  fit <- rspacox_fit(X, y[, "time"], y[, "status"], as.matrix(data[, pred, drop = FALSE]),
                     X_u, as.matrix(unlabeled[, pred, drop = FALSE]), tau = tau,
                     censoring = censoring, crossfit = crossfit, n_folds = n_folds, folds = folds, seed = seed,
                     solver = solver, control = control)
  fit$call <- call
  fit$pred <- pred
  fit
}

#' RSPA-Cox, matrix interface
#'
#' The computation behind [rspacox()], with the same arguments as the Python function
#' `rspacox.rspacox`.
#'
#' @param X Labeled covariate matrix (n x p), without an intercept column.
#' @param time,event Labeled follow-up times (positive) and event indicators (0/1).
#' @param pred Labeled predicted event times: a vector (one black box) or an n x K matrix;
#'   positive, larger for a later event, `Inf` when no event is expected.
#' @param X_unlabeled Unlabeled covariate matrix (m x p).
#' @param pred_unlabeled Unlabeled predicted event times: a vector or an m x K matrix.
#' @inheritParams rspacox
#' @return An object of class `"rspacox"`; see [rspacox()].
#' @export
rspacox_fit <- function(X, time, event, pred, X_unlabeled, pred_unlabeled, tau,
                        censoring = c("km", "cox"), crossfit = FALSE, n_folds = 5L,
                        folds = NULL, seed = NULL, solver = c("one_step", "root"),
                        control = rspacox_control()) {
  solver <- match.arg(solver)
  censoring <- match.arg(censoring)
  d <- validated_data(X, time, event, pred, X_unlabeled, pred_unlabeled, tau, censoring)
  n <- nrow(d$X)
  m <- nrow(d$X_u)
  names <- colnames(d$X)
  if (is.null(names)) names <- paste0("x", seq_len(ncol(d$X)))
  split <- fold_rows(n, crossfit, n_folds, folds, seed)

  supervised <- fit_supervised(d)
  if (!supervised$converged) {
    stop("the supervised fit did not converge: ", supervised$message, call. = FALSE)
  }
  beta_sup <- supervised$beta
  vcov_sup <- supervised_vcov(d, beta_sup)

  unlabeled_fraction <- m / (n + m)
  estimates <- vector("list", length(split$rows))
  plugins <- vector("list", length(split$rows))
  for (f in seq_along(split$rows)) {
    if (crossfit) {
      retained <- subset_labeled(d, setdiff(seq_len(n), split$rows[[f]]))
      plugin <- fit_supervised(retained)
      if (!plugin$converged) {
        stop(sprintf("the supervised fit without fold %d did not converge: %s", f,
                     plugin$message), call. = FALSE)
      }
    } else {
      retained <- d
      plugin <- supervised
    }
    plugins[[f]] <- plugin$beta
    estimates[[f]] <- optimal_weight(retained, plugin$beta, unlabeled_fraction, control$rcond)
  }
  weights <- lapply(estimates, `[[`, "weight")
  average_weight <- Reduce(`+`, Map(function(rows, w) (length(rows) / n) * w,
                                    split$rows, weights))
  eq <- function(beta) rspa_equation(beta, d, split$rows, weights)
  sol <- if (solver == "one_step") {
    solve_one_step(eq, beta_sup, d)
  } else {
    solve_root(eq, beta_sup, control$tol, control$max_iter)
  }
  p <- ncol(d$X)
  if (sol$converged) {
    vcov <- rspa_vcov(d, sol$beta, split$rows, weights, average_weight)
  } else {
    warning("RSPA-Cox did not converge: ", sol$message, call. = FALSE)
    vcov <- matrix(NA_real_, p, p)
  }
  dimnames(vcov) <- dimnames(vcov_sup) <- list(names, names)
  coefficients <- stats::setNames(sol$beta, names)

  structure(list(
    coefficients = coefficients, var = vcov,
    supervised = list(coefficients = stats::setNames(beta_sup, names), var = vcov_sup),
    weight_matrix = average_weight, fold_weight_matrices = weights, folds = split$labels,
    tau = d$tau, censoring = censoring, crossfit = crossfit,
    n_folds = if (crossfit) length(split$rows) else 1L,
    solver = solver, converged = sol$converged, residual_norm = sol$residual_norm,
    message = sol$message, n_labeled = n, n_unlabeled = m,
    n_events_tau = sum(d$event & d$time <= d$tau), n_blackboxes = ncol(d$pred),
    detail = list(fold_plugin_beta = plugins,
                  fold_sigma_a = lapply(estimates, `[[`, "sigma_a"),
                  fold_gamma = lapply(estimates, `[[`, "gamma")),
    call = match.call()
  ), class = "rspacox")
}

#' Control settings for RSPA-Cox
#'
#' @param tol Tolerance of the root solver (`solver = "root"`).
#' @param max_iter Maximum number of iterations of the root solver.
#' @param rcond Relative cutoff for the pseudoinverse when the covariance of the
#'   auxiliary influences is singular.
#' @return A list of settings.
#' @export
rspacox_control <- function(tol = 1e-8, max_iter = 1000L, rcond = 1e-12) {
  list(tol = tol, max_iter = max_iter, rcond = rcond)
}

PRED_MESSAGE <- paste(
  "must hold predicted event times: positive, larger for a later event, and Inf when no",
  "event is expected; risk scores and linear predictors are not predicted times")

as_predictions <- function(value, name, rows) {
  value <- as_numeric_matrix(value, name, rows, allow_inf = TRUE)
  if (anyNA(value) || any(value <= 0)) stop(name, " ", PRED_MESSAGE, call. = FALSE)
  value
}

as_numeric_matrix <- function(value, name, rows = NULL, allow_inf = FALSE) {
  if (is.data.frame(value)) value <- as.matrix(value)
  if (is.null(dim(value))) value <- matrix(value, ncol = 1)
  if (!is.numeric(value) || length(dim(value)) != 2 || nrow(value) < 1 || ncol(value) < 1) {
    stop(sprintf("%s must be a nonempty numeric vector or matrix", name), call. = FALSE)
  }
  if (!is.null(rows) && nrow(value) != rows) {
    stop(sprintf("%s must have %d rows", name, rows), call. = FALSE)
  }
  if (!allow_inf && !all(is.finite(value))) {
    stop(sprintf("%s must be finite (no missing values)", name), call. = FALSE)
  }
  storage.mode(value) <- "double"
  value
}

validated_data <- function(X, time, event, pred, X_u, pred_u, tau, censoring = "km") {
  X <- as_numeric_matrix(X, "X")
  n <- nrow(X)
  if (!is.numeric(time) || length(time) != n || !all(is.finite(time)) || any(time <= 0)) {
    stop(sprintf("time must hold %d finite positive values", n), call. = FALSE)
  }
  event <- as.vector(event)
  if (length(event) != n || anyNA(event) || !all(event %in% c(0, 1))) {
    stop(sprintf("event must hold %d values that are 0 or 1", n), call. = FALSE)
  }
  pred <- as_predictions(pred, "pred", n)
  X_u <- as_numeric_matrix(X_u, "X_unlabeled")
  if (ncol(X_u) != ncol(X)) {
    stop(sprintf("X_unlabeled must have the %d columns of X", ncol(X)), call. = FALSE)
  }
  pred_u <- as_predictions(pred_u, "pred_unlabeled", nrow(X_u))
  if (ncol(pred_u) != ncol(pred)) {
    stop("pred and pred_unlabeled must have the same number of black boxes", call. = FALSE)
  }
  if (!is.numeric(tau) || length(tau) != 1 || !is.finite(tau) || tau <= 0) {
    stop("tau must be positive and finite", call. = FALSE)
  }
  with_censoring_fit(list(X = X, time = as.double(time), event = event == 1, pred = pred,
                          X_u = X_u, pred_u = pred_u, tau = as.double(tau),
                          censoring = censoring))
}

MIN_FOLD_SIZE <- 2L

fold_rows <- function(n, crossfit, n_folds, folds, seed) {
  if (!isTRUE(crossfit)) {
    if (!is.null(folds)) stop("folds is used only with crossfit = TRUE", call. = FALSE)
    return(list(rows = list(seq_len(n)), labels = NULL))
  }
  if (!is.null(folds)) {
    if (length(folds) != n) {
      stop(sprintf("folds must hold one label per labeled subject (%d)", n), call. = FALSE)
    }
    rows <- lapply(sort(unique(folds)), function(v) which(folds == v))
  } else {
    if (!is.numeric(n_folds) || length(n_folds) != 1 || n_folds != round(n_folds) ||
        n_folds < 2) {
      stop("n_folds must be an integer of at least 2", call. = FALSE)
    }
    shuffled <- with_seed(seed, sample.int(n))
    sizes <- rep(n %/% n_folds, n_folds) + (seq_len(n_folds) <= n %% n_folds)
    rows <- lapply(split(shuffled, rep(seq_len(n_folds), sizes)), sort)
    names(rows) <- NULL
  }
  if (length(rows) < 2) stop("cross-fitting needs at least 2 folds", call. = FALSE)
  if (any(lengths(rows) < MIN_FOLD_SIZE)) {
    stop(sprintf("every fold must hold at least %d labeled subjects", MIN_FOLD_SIZE),
         call. = FALSE)
  }
  labels <- integer(n)
  for (f in seq_along(rows)) labels[rows[[f]]] <- f
  list(rows = rows, labels = labels)
}

with_seed <- function(seed, expr) {
  if (is.null(seed)) return(expr)
  had_seed <- exists(".Random.seed", envir = globalenv(), inherits = FALSE)
  if (had_seed) old <- get(".Random.seed", envir = globalenv(), inherits = FALSE)
  on.exit(if (had_seed) {
    assign(".Random.seed", old, envir = globalenv())
  } else {
    rm(".Random.seed", envir = globalenv())
  })
  set.seed(seed)
  expr
}
