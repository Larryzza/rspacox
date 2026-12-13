#' @export
coef.rspacox <- function(object, ...) object$coefficients

#' @export
vcov.rspacox <- function(object, ...) object$var

#' @export
nobs.rspacox <- function(object, ...) object$n_labeled

#' @export
confint.rspacox <- function(object, parm, level = 0.95, ...) {
  stats::confint.default(object, parm = parm, level = level, ...)
}

#' @export
summary.rspacox <- function(object, ...) {
  se <- sqrt(diag(object$var))
  se_sup <- sqrt(diag(object$supervised$var))
  z <- object$coefficients / se
  table <- cbind(coef = object$coefficients, se = se, se_supervised = se_sup,
                 se_ratio = se / se_sup, z = z, p = 2 * stats::pnorm(-abs(z)))
  structure(list(table = table, object = object), class = "summary.rspacox")
}

#' @export
print.summary.rspacox <- function(x, digits = max(3L, getOption("digits") - 3L), ...) {
  o <- x$object
  cf <- if (o$crossfit) sprintf("%d-fold cross-fitting", o$n_folds) else "no cross-fitting"
  weights <- if (identical(o$censoring, "cox")) "Cox model for censoring given X" else "Kaplan-Meier"
  cat(sprintf("RSPA-Cox (IPCW Cox truncated at tau = %g; censoring weights: %s; %s; solver %s)\n",
              o$tau, weights, cf, o$solver))
  cat(sprintf("labeled n = %d (%d events by tau), unlabeled m = %d, black boxes K = %d\n\n",
              o$n_labeled, o$n_events_tau, o$n_unlabeled, o$n_blackboxes))
  stats::printCoefmat(x$table, digits = digits, P.values = TRUE, has.Pvalue = TRUE,
                      cs.ind = 1:3, tst.ind = 5, ...)
  if (!o$converged) cat("\nwarning: not converged (", o$message, ")\n", sep = "")
  invisible(x)
}

#' @export
print.rspacox <- function(x, ...) {
  print(summary(x), ...)
  invisible(x)
}
