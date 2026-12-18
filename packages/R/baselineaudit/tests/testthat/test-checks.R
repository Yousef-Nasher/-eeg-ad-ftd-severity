# Behaviour of each check on simulated data with known answers.

sim <- function(n = 80, signal = 0, p = 10, seed = 0) {
  set.seed(seed)
  y <- c(rep(1L, n %/% 2), rep(0L, n - n %/% 2))
  cov <- 2 * y + rnorm(n)
  X <- matrix(rnorm(n * p), n, p)
  X[, 1] <- X[, 1] + signal * (y - 0.5) * 2
  list(X = X, y = y, cov = cov)
}

test_that("auc_rows is the Mann-Whitney AUC, ties count one half", {
  y <- c(1, 1, 0, 0, 1, 0)
  s <- c(3, 2, 2, 1, 2, 0)
  # pairs (pos, neg): 3>2,3>1,3>0, 2=2,2>1,2>0, 2=2,2>1,2>0 -> (7 + 2*0.5)/9
  expect_equal(auc_rows(y, s), 8 / 9)
  expect_equal(length(auc_rows(y, rbind(s, -s))), 2L)
  expect_equal(auc_rows(y, -s), 1 - 8 / 9)
})

test_that("logistic fit agrees with glm when the penalty is tiny", {
  d <- sim(signal = 1, seed = 1)
  f <- fit_logistic(d$X[, 1:3], d$y, C = 1e8, standardize = FALSE)
  g <- glm(d$y ~ d$X[, 1:3], family = binomial())
  expect_equal(unname(f$coef), unname(coef(g)), tolerance = 1e-4)
})

test_that("baseline direction flips the AUC", {
  d <- sim()
  up <- baseline_auc(d$y, d$cov, TRUE, n_boot = 100)
  down <- baseline_auc(d$y, d$cov, FALSE, n_boot = 100)
  expect_equal(up$auc, 1 - down$auc)
  expect_gt(up$auc, 0.8)
  expect_true(up$ci_low < up$auc && up$auc < up$ci_high)
})

test_that("folds are stratified and reproducible", {
  y <- c(rep(1L, 36), rep(0L, 23))
  F <- make_folds(y, 3, seed = 7)
  expect_equal(dim(F), c(3L, 59L))
  expect_identical(F, make_folds(y, 3, seed = 7))
  for (r in 1:3) for (k in 0:4) expect_true(sum(y[F[r, ] == k]) %in% 7:8)
})

test_that("cross-validation finds real signal and not noise", {
  s <- sim(signal = 2, seed = 2)
  expect_gt(cv_auc(s$X, s$y, n_repeats = 5, n_boot = 50)$auc, 0.85)
  n <- sim(signal = 0, seed = 3)
  r <- cv_auc(n$X, n$y, n_repeats = 5, n_boot = 50)
  expect_true(r$auc > 0.25 && r$auc < 0.75)
  expect_gt(permutation_test(n$X, n$y, r$auc, n_perm = 49), 0.05)
})

test_that("signal is significant in the permutation test", {
  s <- sim(signal = 1.5, seed = 4)
  r <- cv_auc(s$X, s$y, n_repeats = 5, n_boot = 50)
  expect_lt(permutation_test(s$X, s$y, r$auc, n_perm = 49), 0.05)
})

test_that("features that copy the covariate add nothing", {
  d <- sim(seed = 5)
  set.seed(50)
  X <- sapply(1:5, function(i) d$cov + rnorm(length(d$y), sd = 0.5))
  r <- incremental_value(X, d$y, d$cov, n_repeats = 5, n_boot = 100, n_perm = 0)
  expect_lt(abs(r$delta_auc), 0.05)
})

test_that("independent signal adds value", {
  d <- sim(signal = 1.5, seed = 6)
  r <- incremental_value(d$X, d$y, d$cov, n_repeats = 5, n_boot = 100, n_perm = 49)
  expect_gt(r$delta_auc, 0.03)
  expect_lt(r$perm_p, 0.05)
})

test_that("likelihood-ratio test detects signal and not noise", {
  s <- sim(signal = 2.5, seed = 8)
  n <- sim(signal = 0, seed = 9)
  expect_lt(lr_test(s$X, s$y, s$cov, 3)$p, 0.01)
  expect_gt(lr_test(n$X, n$y, n$cov, 3)$p, 0.01)
})

test_that("overlap range and its errors", {
  expect_equal(overlap_range(c(1, 1, 1, 0, 0, 0), c(4, 10, 23, 18, 20, 27)), c(18, 23))
  expect_error(overlap_range(c(1, 1, 0, 0), c(1, 2, 5, 6)), "do not overlap")
})

test_that("leakage check shows inflation from record-wise splits", {
  set.seed(12)
  n_people <- 30; per <- 20
  y_person <- c(rep(1L, 15), rep(0L, 15))
  off <- matrix(rnorm(n_people * 4, sd = 2), n_people, 4)
  X <- do.call(rbind, lapply(1:n_people, function(i)
    sweep(matrix(rnorm(per * 4, sd = 0.3), per, 4), 2, off[i, ], "+")))
  # the class has no effect; people differ only by personal offsets.
  # Record-wise splits put a person's records on both sides, so the model
  # partly recognises people; person-wise splits cannot.
  y <- rep(y_person, each = per)
  g <- rep(seq_len(n_people), each = per)
  X <- cbind(X, X^2)
  r <- leakage_check(X, y, g, n_repeats = 3)
  expect_lt(r$person_wise$person_auc, 0.75)
  expect_gt(r$record_wise$record_auc, r$person_wise$record_auc)
})

test_that("bad inputs are rejected", {
  expect_error(cv_auc(matrix(0, 5, 2), c(0, 1, 0)), "rows")
  expect_error(cv_auc(matrix(0, 4, 2), c(1, 1, 1, 1)), "both classes")
  X <- matrix(1, 6, 2); X[1, 1] <- NA
  expect_error(cv_auc(X, c(0, 1, 0, 1, 0, 1)), "missing")
})

test_that("audit runs and prints a report", {
  d <- sim(seed = 13)
  out <- expect_output(audit(d$X, d$y, d$cov, n_repeats = 3, n_boot = 50, n_perm = 9),
                       "Covariate alone")
  expect_s3_class(out, "baseline_audit")
  expect_named(out, c("covariate_alone", "features_alone", "added_value", "lr_test", "matched"))
})
