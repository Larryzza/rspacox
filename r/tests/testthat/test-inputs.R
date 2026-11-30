# Input handling and validation.

sim <- function(n = 120, m = 300, seed = 1) {
  set.seed(seed)
  x <- matrix(rnorm(2 * (n + m)), ncol = 2)
  t_event <- rexp(n + m, 0.2 * exp(drop(x %*% c(0.5, -0.3))))
  t_cens <- runif(n + m, 1, 12)
  pred <- t_event * exp(rnorm(n + m, sd = 0.5))
  all <- data.frame(time = pmin(t_event, t_cens), status = as.integer(t_event <= t_cens),
                    x1 = x[, 1], x2 = x[, 2], grp = factor(sample(c("a", "b", "c"), n + m, TRUE)),
                    pred = pred)
  list(labeled = all[seq_len(n), ], unlabeled = all[-seq_len(n), ])
}

test_that("formula interface and methods work", {
  s <- sim()
  fit <- srppcox(Surv(time, status) ~ x1 + x2, data = s$labeled, unlabeled = s$unlabeled,
                 pred = "pred", tau = 4)
  expect_s3_class(fit, "srppcox")
  expect_named(coef(fit), c("x1", "x2"))
  expect_equal(dim(vcov(fit)), c(2L, 2L))
  expect_equal(dim(confint(fit)), c(2L, 2L))
  expect_equal(nobs(fit), 120L)
  expect_null(fit$folds)
  expect_output(print(fit), "SRPP-Cox")
  expect_equal(colnames(summary(fit)$table),
               c("coef", "se", "se_supervised", "se_ratio", "z", "p"))
})

test_that("factors use the labeled contrasts for the unlabeled data", {
  s <- sim()
  s$unlabeled$grp <- factor(as.character(s$unlabeled$grp), levels = c("c", "b", "a"))
  fit <- srppcox(Surv(time, status) ~ x1 + grp, data = s$labeled, unlabeled = s$unlabeled,
                 pred = "pred", tau = 4)
  expect_named(coef(fit), c("x1", "grpb", "grpc"))
})

test_that("seeded cross-fitting is reproducible and leaves the random state alone", {
  s <- sim()
  set.seed(99)
  before <- .Random.seed
  a <- srppcox(Surv(time, status) ~ x1 + x2, data = s$labeled, unlabeled = s$unlabeled,
               pred = "pred", tau = 4, crossfit = TRUE, n_folds = 3, seed = 7)
  expect_identical(.Random.seed, before)
  b <- srppcox(Surv(time, status) ~ x1 + x2, data = s$labeled, unlabeled = s$unlabeled,
               pred = "pred", tau = 4, crossfit = TRUE, n_folds = 3, seed = 7)
  expect_identical(a$folds, b$folds)
  expect_identical(coef(a), coef(b))
  expect_equal(a$n_folds, 3L)
  expect_equal(as.vector(table(a$folds)), c(40L, 40L, 40L))
})

test_that("Inf predicted times mean no event expected", {
  s <- sim()
  f <- Surv(time, status) ~ x1 + x2
  beyond <- s
  never <- s
  for (part in c("labeled", "unlabeled")) {
    beyond[[part]]$pred <- ifelse(s[[part]]$pred > 4, 1e6, s[[part]]$pred)
    never[[part]]$pred <- ifelse(s[[part]]$pred > 4, Inf, s[[part]]$pred)
  }
  a <- srppcox(f, beyond$labeled, beyond$unlabeled, "pred", tau = 4)
  b <- srppcox(f, never$labeled, never$unlabeled, "pred", tau = 4)
  expect_equal(coef(b), coef(a), tolerance = 1e-12)
  expect_equal(vcov(b), vcov(a), tolerance = 1e-10)
  for (bad in c(NA, NaN, -Inf, 0, -1)) {
    u <- s$unlabeled
    u$pred[3] <- bad
    expect_error(srppcox(f, s$labeled, u, "pred", tau = 4), "risk scores and linear predictors")
  }
})

test_that("invalid inputs are rejected", {
  s <- sim()
  f <- Surv(time, status) ~ x1 + x2
  bad <- s$labeled
  bad$pred <- -bad$pred
  expect_error(srppcox(f, bad, s$unlabeled, "pred", tau = 4), "positive")
  expect_error(srppcox(f, s$labeled, s$unlabeled, "nope", tau = 4), "no column")
  expect_error(srppcox(f, s$labeled, s$unlabeled, "pred", tau = Inf), "tau")
  expect_error(srppcox(f, s$labeled, s$unlabeled, "pred", tau = 4, solver = "newton"))
  expect_error(srppcox(f, s$labeled, s$unlabeled, "pred", tau = 4, folds = rep(1, 120)),
               "crossfit = TRUE")
  expect_error(srppcox(f, s$labeled, s$unlabeled, "pred", tau = 4, crossfit = TRUE,
                       n_folds = 1), "n_folds")
  na <- s$labeled
  na$x1[3] <- NA
  expect_error(srppcox(f, na, s$unlabeled, "pred", tau = 4), "finite")
  expect_error(srppcox_fit(as.matrix(s$labeled[, c("x1", "x2")]), s$labeled$time,
                           s$labeled$status * 2, s$labeled$pred,
                           as.matrix(s$unlabeled[, c("x1", "x2")]), s$unlabeled$pred, tau = 4),
               "0 or 1")
  expect_error(srppcox_fit(as.matrix(s$labeled[, c("x1", "x2")]), s$labeled$time,
                           s$labeled$status, s$labeled$pred,
                           as.matrix(s$unlabeled[, "x1", drop = FALSE]), s$unlabeled$pred,
                           tau = 4), "columns")
})
