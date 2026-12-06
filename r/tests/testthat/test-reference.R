# Agreement with the reference results in shared/reference (research implementation).

closed_form <- 1e-8
root_tol <- 1e-6

for (name in DATASETS) {
  for (censoring in CENSORING) for (case in CASES) {
    test_that(sprintf("%s %s (%s censoring weights) matches the reference", name, case, censoring), {
      skip_without_reference()
      r <- load_reference(name)
      spec <- reference_block(r, censoring)$cases[[case]]
      fit <- fit_case(r, case, censoring)
      expect_identical(fit$censoring, censoring)
      tol <- if (spec$solver == "root") root_tol else closed_form
      expect_true(fit$converged)
      expect_close(coef(fit), unlist(spec$coef), tol)
      expect_close(vcov(fit), as_matrix_rows(spec$vcov), tol)
      expect_close(fit$weight_matrix, as_matrix_rows(spec$weight_matrix), closed_form)
      for (f in seq_len(spec$n_folds)) {
        expect_close(fit$fold_weight_matrices[[f]],
                     as_matrix_rows(spec$fold_weight_matrices[[f]]), closed_form)
        expect_close(fit$detail$fold_plugin_beta[[f]], unlist(spec$fold_plugin_beta[[f]]),
                     closed_form)
        expect_close(fit$detail$fold_sigma_a[[f]], as_matrix_rows(spec$fold_sigma_a[[f]]),
                     closed_form)
        expect_close(fit$detail$fold_gamma[[f]], as_matrix_rows(spec$fold_gamma[[f]]),
                     closed_form)
      }
    })
  }

  test_that(sprintf("%s supervised fit and target with Cox censoring weights match the reference", name), {
    skip_without_reference()
    r <- load_reference(name)
    block <- r$ref$censoring_cox
    fit <- fit_case(r, "nocf_one_step", "cox")
    expect_close(fit$supervised$coefficients, unlist(block$supervised$coef), closed_form)
    expect_close(fit$supervised$var, as_matrix_rows(block$supervised$vcov), closed_form)
    comp <- block$components_at_supervised
    beta <- unlist(comp$beta)
    d <- r$data
    event <- d$event == 1
    expect_close(srppcox:::cox_ipcw_score(d$X, d$time, event, beta, r$ref$tau),
                 unlist(comp$target_score), 1e-8, atol = 1e-12)
    expect_close(srppcox:::cox_ipcw_derivative(d$X, d$time, event, beta, r$ref$tau),
                 as_matrix_rows(comp$target_derivative), closed_form)
  })

  test_that(sprintf("%s supervised fit and components match the reference", name), {
    skip_without_reference()
    r <- load_reference(name)
    fit <- fit_case(r, "nocf_one_step")
    expect_close(fit$supervised$coefficients, unlist(r$ref$supervised$coef), closed_form)
    expect_close(fit$supervised$var, as_matrix_rows(r$ref$supervised$vcov), closed_form)
    expect_equal(fit$n_events_tau, r$ref$n_events_tau_labeled)

    comp <- r$ref$components_at_supervised
    beta <- unlist(comp$beta)
    d <- r$data
    tau <- r$ref$tau
    event <- d$event == 1
    expect_close(srppcox:::ipcw_score(d$X, d$time, event, beta, tau),
                 unlist(comp$target_score), 1e-8, atol = 1e-12)
    expect_close(srppcox:::ipcw_derivative(d$X, d$time, event, beta, tau),
                 as_matrix_rows(comp$target_derivative), closed_form)
    for (k in seq_len(ncol(d$pred))) {
      expect_close(srppcox:::pseudo_score(d$X, d$pred[, k], beta, tau),
                   unlist(comp$pseudo_score_labeled[[k]]), closed_form)
      expect_close(srppcox:::pseudo_score(d$X_unlabeled, d$pred_unlabeled[, k], beta, tau),
                   unlist(comp$pseudo_score_unlabeled[[k]]), closed_form)
    }
  })
}

test_that("the formula interface gives the matrix-interface fit", {
  skip_without_reference()
  r <- load_reference("two_boxes_ties")
  form <- stats::as.formula(paste("Surv(time, status) ~", paste(r$x_names, collapse = " + ")))
  a <- srppcox(form, data = r$labeled, unlabeled = r$unlabeled, pred = r$pred_names,
               tau = r$ref$tau, crossfit = TRUE, folds = r$folds)
  b <- fit_case(r, "cf5_one_step")
  expect_equal(coef(a), coef(b))
  expect_equal(vcov(a), vcov(b))
})
