#' @export
audit <- function(X, y, covariate, higher_is_positive = TRUE, adjust = NULL,
                  n_repeats = 50, C = 0.1, seed = 42, n_boot = 2000, n_perm = 1000,
                  verbose = TRUE) {
  X <- as.matrix(X); y <- as.integer(y); c <- as.numeric(covariate)
  base <- baseline_auc(y, c, higher_is_positive, n_boot, seed)
  feat <- cv_auc(X, y, n_repeats = n_repeats, C = C, seed = seed, n_boot = n_boot)
  feat$perm_p <- if (n_perm > 0) permutation_test(X, y, feat$auc, n_perm, C, seed) else NA
  feat$oof <- NULL; feat$per_repeat <- NULL
  inc <- incremental_value(X, y, c, n_repeats = n_repeats, C = C, seed = seed,
                           n_boot = n_boot, n_perm = n_perm)
  covs <- if (is.null(adjust)) matrix(c, ncol = 1) else cbind(c, as.matrix(adjust))
  lrt <- lr_test(X, y, covs)
  mat <- tryCatch(matched_subset(X, y, c, n_repeats = n_repeats, C = C, seed = seed,
                                 n_boot = n_boot, n_perm = n_perm),
                  error = function(e) list(error = conditionMessage(e)))
  out <- structure(list(covariate_alone = base, features_alone = feat, added_value = inc,
                        lr_test = lrt, matched = mat), class = "baseline_audit")
  if (verbose) print(out)
  invisible(out)
}

#' @export
print.baseline_audit <- function(x, ...) {
  b <- x$covariate_alone; f <- x$features_alone; i <- x$added_value
  l <- x$lr_test; m <- x$matched
  cat("Baseline audit\n")
  cat(sprintf("  Covariate alone (no fitting):  AUC %.2f (%.2f to %.2f)\n", b$auc, b$ci_low, b$ci_high))
  cat(sprintf("  Features alone (person-wise):  AUC %.2f (%.2f to %.2f), p = %.3f\n",
              f$auc, f$ci_low, f$ci_high, f$perm_p))
  cat(sprintf("  Added to covariate:            dAUC %+.3f (%+.3f to %+.3f), p = %.3f\n",
              i$delta_auc, i$ci_low, i$ci_high, i$perm_p))
  cat(sprintf("  Likelihood-ratio test:         chi2 %.1f (df %d), p = %.3f\n", l$lr_stat, l$df, l$p))
  if (!is.null(m$error)) {
    cat(sprintf("  Matched subset:                not run (%s)\n", m$error))
  } else {
    cat(sprintf("  Matched on covariate %g to %g (%d/%d): AUC %.2f (%.2f to %.2f), p = %.3f\n",
                m$range[1], m$range[2], m$n_pos, m$n_neg, m$auc, m$ci_low, m$ci_high, m$perm_p))
  }
  invisible(x)
}
