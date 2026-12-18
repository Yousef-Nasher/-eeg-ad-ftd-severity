# R must give the same answers as the Python package (and the paper) on the
# same data and the same folds. Expected values were written by Python
# (packages/make_fixtures.py).

dat <- function(f) test_path("data", f)

cohort <- function() {
  d <- read.csv(dat("ds004504_ad_ftd.csv"))
  feats <- setdiff(names(d), c("participant_id", "Group", "Gender", "Age", "MMSE"))
  list(X = as.matrix(d[, feats]), y = as.integer(d$Group == "A"), M = d$MMSE,
       age = d$Age, sex = as.numeric(d$Gender == "M"))
}

ex <- jsonlite::fromJSON(dat("expected_python.json"))
folds <- as.matrix(read.csv(dat("folds_ds004504.csv"), header = FALSE))

test_that("cohort is the 36 AD and 23 FTD patients", {
  c <- cohort()
  expect_equal(dim(c$X), c(59L, 34L))
  expect_equal(sum(c$y), 36L)
})

test_that("MMSE alone: same AUC as Python and the paper", {
  c <- cohort()
  expect_equal(baseline_auc(c$y, c$M, higher_is_positive = FALSE, n_boot = 50)$auc,
               ex$baseline_auc_mmse, tolerance = 1e-10)
  expect_equal(ex$baseline_auc_mmse, 0.8061594, tolerance = 1e-6)
})

test_that("cross-validated EEG AUC matches Python on the same folds", {
  c <- cohort()
  r <- cv_auc(c$X, c$y, folds = folds, n_boot = 50)
  expect_equal(r$auc, ex$cv_auc_spectral, tolerance = 1e-3)
  expect_lt(max(abs(r$per_repeat - ex$cv_auc_per_repeat)), 0.005)
})

test_that("cross-validated MMSE model matches Python on the same folds", {
  c <- cohort()
  expect_equal(cv_auc(c$M, c$y, folds = folds, n_boot = 50)$auc,
               ex$cv_auc_mmse_only, tolerance = 1e-6)
})

test_that("likelihood-ratio test matches Python", {
  c <- cohort()
  r <- lr_test(c$X, c$y, cbind(c$M, c$age, c$sex))
  expect_equal(r$lr_stat, ex$lr_test_stat, tolerance = 1e-5)
  expect_equal(r$df, 5)
})

test_that("MMSE overlap range is 18 to 23", {
  c <- cohort()
  expect_equal(overlap_range(c$y, c$M), unlist(ex$overlap_range))
  m <- matched_subset(c$X, c$y, c$M, n_repeats = 5, n_boot = 50, n_perm = 0)
  expect_equal(c(m$n_pos, m$n_neg), c(23L, 14L))
  expect_lt(m$covariate_auc_in_subset, 0.55)
})

test_that("EEG adds nothing to MMSE in R either", {
  c <- cohort()
  r <- incremental_value(c$X, c$y, c$M, folds = folds[1:10, ], n_boot = 100, n_perm = 0)
  expect_lt(abs(r$delta_auc), 0.03)
  expect_lt(r$ci_low, 0)
})
