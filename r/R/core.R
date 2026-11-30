# Numerical core of SRPP-Cox; mirrors python/src/srppcox/_risk_sets.py, _scores.py, _core.py.
#
# Notation: n labeled and m unlabeled subjects, p covariates, K black boxes. Weight matrices
# are p x (K p); auxiliary score differences are stacked black box by black box.

MAX_ETA_RANGE <- 600

# ---------------------------------------------------------------------------- helpers

rev_cumsum <- function(m) {
  if (is.matrix(m)) {
    for (j in seq_len(ncol(m))) m[, j] <- rev(cumsum(rev(m[, j])))
    m
  } else {
    rev(cumsum(rev(m)))
  }
}

cumsum_cols <- function(m) {
  for (j in seq_len(ncol(m))) m[, j] <- cumsum(m[, j])
  m
}

# Sum the rows of `v` (vector or matrix) within each distinct time; `g` is 1..k.
group_sum <- function(v, g, k) {
  if (is.matrix(v)) {
    out <- matrix(0, k, ncol(v))
    s <- rowsum(v, g, reorder = TRUE)
    out[as.integer(rownames(s)), ] <- s
    out
  } else {
    out <- numeric(k)
    s <- rowsum(v, g, reorder = TRUE)
    out[as.integer(rownames(s))] <- s[, 1]
    out
  }
}

centered_cov <- function(m) {
  centered <- sweep(m, 2, colMeans(m))
  out <- crossprod(centered) / nrow(m)
  (out + t(out)) / 2
}

sandwich <- function(h, meat, n) {
  left <- solve(h, meat)
  out <- t(solve(h, t(left))) / n
  (out + t(out)) / 2
}

# Rank and pseudoinverse with the conventions of numpy.linalg.matrix_rank / pinv.
svd_rank <- function(m) {
  s <- svd(m, nu = 0, nv = 0)$d
  sum(s > max(s) * max(dim(m)) * .Machine$double.eps)
}

pinv <- function(m, rcond = 1e-12) {
  s <- svd(m)
  keep <- s$d > rcond * max(s$d)
  s$v[, keep, drop = FALSE] %*% (t(s$u[, keep, drop = FALSE]) / s$d[keep])
}

# ---------------------------------------------------------------------------- risk sets

# Breslow convention: subjects whose time equals t are at risk at t.
risk_sets <- function(X, time, beta, second_moment = FALSE) {
  eta <- drop(X %*% beta)
  if (length(eta) && diff(range(eta)) > MAX_ETA_RANGE) {
    stop("the range of the linear predictor is too wide; standardize the covariates",
         call. = FALSE)
  }
  w <- exp(eta - max(eta))
  times <- sort(unique(time))
  g <- match(time, times)
  k <- length(times)
  s0 <- rev_cumsum(group_sum(w, g, k))
  xbar <- rev_cumsum(group_sum(w * X, g, k)) / s0
  v <- NULL
  if (second_moment) {
    p <- ncol(X)
    a <- rep(seq_len(p), each = p)
    b <- rep(seq_len(p), times = p)
    s2 <- rev_cumsum(group_sum(w * X[, a, drop = FALSE] * X[, b, drop = FALSE], g, k)) / s0
    v <- s2 - xbar[, a, drop = FALSE] * xbar[, b, drop = FALSE]   # k x p^2, entry (a, b)
  }
  at_risk <- rev_cumsum(group_sum(rep(1, length(time)), g, k))
  list(g = g, k = k, w = w, s0 = s0, xbar = xbar, v = v, at_risk = at_risk)
}

breslow_residual_integral <- function(X, sets, jump) {
  a <- cumsum(jump)
  b <- cumsum_cols(jump * sets$xbar)
  g <- sets$g
  sets$w * (X * a[g] - b[g, , drop = FALSE])
}

# ---------------------------------------------------------------------------- scores

ipcw_grouped <- function(X, time, event, beta, tau) {
  sets <- risk_sets(X, time, beta, second_moment = TRUE)
  counted <- event & time <= tau
  censored <- group_sum(as.numeric(!event), sets$g, sets$k)
  g_hat <- c(1, cumprod(1 - censored / sets$at_risk))[seq_len(sets$k)]
  events <- group_sum(as.numeric(counted), sets$g, sets$k)
  used <- events > 0
  if (any(g_hat[used] <= 0)) {
    stop("the reverse Kaplan-Meier estimate reaches zero before tau; reduce tau", call. = FALSE)
  }
  inverse_g <- ifelse(used, 1 / ifelse(used, g_hat, 1), 0)
  c(sets, list(counted = counted, censored = censored, events = events,
               event_x = group_sum(X * counted, sets$g, sets$k), inverse_g = inverse_g))
}

ipcw_score <- function(X, time, event, beta, tau) {
  gr <- ipcw_grouped(X, time, event, beta, tau)
  colSums((gr$event_x - gr$events * gr$xbar) * gr$inverse_g) / nrow(X)
}

ipcw_derivative <- function(X, time, event, beta, tau) {
  gr <- ipcw_grouped(X, time, event, beta, tau)
  p <- ncol(X)
  d <- -matrix(colSums(gr$events * gr$inverse_g * gr$v), p, p, byrow = TRUE) / nrow(X)
  (d + t(d)) / 2
}

ipcw_influence <- function(X, time, event, beta, tau) {
  gr <- ipcw_grouped(X, time, event, beta, tau)
  n <- nrow(X)
  g <- gr$g
  jump <- gr$events * gr$inverse_g / gr$s0
  a <- cumsum(jump)
  b <- cumsum_cols(jump * gr$xbar)
  own <- (X - gr$xbar[g, , drop = FALSE]) * (gr$inverse_g[g] * gr$counted)
  first <- own - gr$w * (X * a[g] - b[g, , drop = FALSE])
  per_time <- (gr$event_x - gr$events * gr$xbar) * gr$inverse_g / n
  kappa <- rev_cumsum(per_time) - per_time
  km_jump <- kappa / (gr$at_risk / n)
  compensator <- cumsum_cols(km_jump * (gr$censored / gr$at_risk))
  second <- km_jump[g, , drop = FALSE] * (!event) - compensator[g, , drop = FALSE]
  first + second
}

pseudo_score <- function(X, pred, beta, tau) {
  counted <- pred <= tau
  if (!any(counted)) return(numeric(ncol(X)))
  sets <- risk_sets(X, pred, beta)
  terms <- X[counted, , drop = FALSE] - sets$xbar[sets$g[counted], , drop = FALSE]
  colSums(terms) / nrow(X)
}

pseudo_influence <- function(X, pred, beta, tau) {
  sets <- risk_sets(X, pred, beta)
  counted <- pred <= tau
  jump <- group_sum(as.numeric(counted), sets$g, sets$k) / sets$s0
  event_terms <- (X - sets$xbar[sets$g, , drop = FALSE]) * counted
  sweep(event_terms, 2, colMeans(event_terms)) - breslow_residual_integral(X, sets, jump)
}

# ---------------------------------------------------------------------------- data

# d: list(X, time, event, pred, X_u, pred_u, tau); pred and pred_u are matrices (one column
# per black box).
subset_labeled <- function(d, rows) {
  d$X <- d$X[rows, , drop = FALSE]
  d$time <- d$time[rows]
  d$event <- d$event[rows]
  d$pred <- d$pred[rows, , drop = FALSE]
  d
}

# ---------------------------------------------------------------------------- supervised

fit_supervised <- function(d, tol = 1e-7, max_iter = 1000L) {
  if (!any(d$event & d$time <= d$tau)) stop("no labeled event at or before tau", call. = FALSE)
  beta <- numeric(ncol(d$X))
  value <- ipcw_score(d$X, d$time, d$event, beta, d$tau)
  norm <- sqrt(sum(value^2))
  score_tolerance <- max(10 * tol, 1e-8)
  message <- "maximum Newton iterations reached"
  for (iter in seq_len(max_iter)) {
    derivative <- ipcw_derivative(d$X, d$time, d$event, beta, d$tau)
    step <- tryCatch(solve(derivative, value), error = function(e) NULL)
    if (is.null(step)) {
      message <- "singular score derivative"
      break
    }
    size <- 1
    repeat {
      candidate <- beta - size * step
      candidate_value <- ipcw_score(d$X, d$time, d$event, candidate, d$tau)
      candidate_norm <- sqrt(sum(candidate_value^2))
      if (candidate_norm < norm || size < 1e-8) break
      size <- size / 2
    }
    improved <- candidate_norm < norm
    if (improved) {
      beta <- candidate
      value <- candidate_value
      norm <- candidate_norm
    }
    if (norm <= 1e-12 || !improved) {
      message <- if (norm <= score_tolerance) "target score solved" else "no further decrease"
      break
    }
  }
  list(beta = beta, converged = norm <= score_tolerance && all(is.finite(beta)),
       score_norm = norm, message = message)
}

supervised_vcov <- function(d, beta) {
  influence <- ipcw_influence(d$X, d$time, d$event, beta, d$tau)
  h <- ipcw_derivative(d$X, d$time, d$event, beta, d$tau)
  sandwich(h, centered_cov(influence), nrow(d$X))
}

# ---------------------------------------------------------------------------- weights

# Pseudo-score influences on the pooled sample (labeled rows first), N x (K p).
auxiliary_influences <- function(d, beta) {
  X <- rbind(d$X, d$X_u)
  pred <- rbind(d$pred, d$pred_u)
  do.call(cbind, lapply(seq_len(ncol(pred)),
                        function(k) pseudo_influence(X, pred[, k], beta, d$tau)))
}

# W = (m / N) (Sigma_A^{-1} Gamma)^T from the labeled and unlabeled data in d.
optimal_weight <- function(d, beta, unlabeled_fraction, rcond = 1e-12) {
  n <- nrow(d$X)
  target <- ipcw_influence(d$X, d$time, d$event, beta, d$tau)
  auxiliary <- auxiliary_influences(d, beta)
  target_c <- sweep(target, 2, colMeans(target))
  sigma_a <- crossprod(sweep(auxiliary, 2, colMeans(auxiliary))) / nrow(auxiliary)
  aux_l <- auxiliary[seq_len(n), , drop = FALSE]
  gamma <- crossprod(sweep(aux_l, 2, colMeans(aux_l)), target_c) / n
  orientation <- if (svd_rank(sigma_a) < nrow(sigma_a)) {
    pinv(sigma_a, rcond) %*% gamma
  } else {
    solve(sigma_a, gamma)
  }
  weight <- t(unlabeled_fraction * orientation)
  if (!all(is.finite(weight))) stop("the optimal weight is not finite", call. = FALSE)
  list(weight = weight, sigma_a = sigma_a, gamma = gamma)
}

# ---------------------------------------------------------------------------- equation

srpp_equation <- function(beta, d, fold_rows, weights) {
  n <- nrow(d$X)
  K <- ncol(d$pred)
  total <- ipcw_score(d$X, d$time, d$event, beta, d$tau)
  unlabeled <- lapply(seq_len(K), function(k) pseudo_score(d$X_u, d$pred_u[, k], beta, d$tau))
  for (f in seq_along(fold_rows)) {
    rows <- fold_rows[[f]]
    differences <- unlist(lapply(seq_len(K), function(k) {
      unlabeled[[k]] - pseudo_score(d$X[rows, , drop = FALSE], d$pred[rows, k], beta, d$tau)
    }))
    total <- total + (length(rows) / n) * drop(weights[[f]] %*% differences)
  }
  total
}

solve_one_step <- function(eq, start, d) {
  h <- ipcw_derivative(d$X, d$time, d$event, start, d$tau)
  beta <- start - solve(h, eq(start))
  if (!all(is.finite(beta))) stop("the one-step update is not finite", call. = FALSE)
  list(beta = beta, residual_norm = sqrt(sum(eq(beta)^2)), converged = TRUE,
       message = "one-step Newton update from the supervised estimate")
}

solve_root <- function(eq, start, tol, max_iter) {
  sol <- nleqslv::nleqslv(start, eq, method = "Newton", global = "dbldog",
                          control = list(xtol = tol, ftol = 1e-12, maxit = max_iter))
  beta <- sol$x
  if (!all(is.finite(beta))) stop("the root solver returned nonfinite coefficients", call. = FALSE)
  norm <- sqrt(sum(eq(beta)^2))
  norm_tolerance <- max(10 * tol, 1e-6)
  converged <- norm <= norm_tolerance
  message <- sol$message
  if (!converged) {
    message <- sprintf("%s; residual norm %.3e exceeds %.3e", message, norm, norm_tolerance)
  }
  list(beta = beta, residual_norm = norm, converged = converged, message = message)
}

# ---------------------------------------------------------------------------- variance

# Sandwich variance with the weights held fixed. Each labeled subject is scored with the
# weight of its own fold; unlabeled subjects carry the fold-size weighted average weight.
srpp_vcov <- function(d, beta, fold_rows, weights, average_weight) {
  n <- nrow(d$X)
  m <- nrow(d$X_u)
  target <- ipcw_influence(d$X, d$time, d$event, beta, d$tau)
  auxiliary <- auxiliary_influences(d, beta)
  aux_l <- auxiliary[seq_len(n), , drop = FALSE]
  aux_u <- auxiliary[n + seq_len(m), , drop = FALSE]
  zeta_l <- target
  for (f in seq_along(fold_rows)) {
    rows <- fold_rows[[f]]
    zeta_l[rows, ] <- zeta_l[rows, , drop = FALSE] -
      aux_l[rows, , drop = FALSE] %*% t(weights[[f]])
  }
  zeta_u <- aux_u %*% t(average_weight)
  v_g <- centered_cov(zeta_l) + (n / m) * centered_cov(zeta_u)
  h <- ipcw_derivative(d$X, d$time, d$event, beta, d$tau)
  sandwich(h, v_g, n)
}
