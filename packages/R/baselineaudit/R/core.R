# Core checks. One row per person; y is 0/1 (1 = positive class).
# Mirrors the Python package 'baselineaudit'.

.as_xy <- function(X, y) {
  X <- as.matrix(X)
  storage.mode(X) <- "double"
  y <- as.integer(y)
  if (nrow(X) != length(y)) stop(sprintf("X has %d rows but y has %d", nrow(X), length(y)))
  if (!setequal(unique(y), c(0L, 1L))) stop("y must contain both classes, coded 0 and 1")
  if (any(!is.finite(X))) stop("X contains missing or infinite values")
  list(X = X, y = y)
}

#' @export
auc_rows <- function(y, P) {
  y <- as.integer(y)
  if (is.null(dim(P))) P <- matrix(P, nrow = 1)
  n1 <- sum(y == 1L); n0 <- length(y) - n1
  apply(P, 1, function(p) {
    r <- rank(p, ties.method = "average")
    (sum(r[y == 1L]) - n1 * (n1 + 1) / 2) / (n1 * n0)
  })
}

#' @export
fit_logistic <- function(X, y, C = 0.1, standardize = TRUE, penalty = TRUE) {
  X <- as.matrix(X)
  mu <- colMeans(X)
  s <- sqrt(colMeans(sweep(X, 2, mu)^2))           # population SD, as scikit-learn
  s[s == 0] <- 1
  if (!standardize) { mu[] <- 0; s[] <- 1 }
  Z <- sweep(sweep(X, 2, mu), 2, s, "/")
  lam <- if (penalty) 1 / C else 0
  p <- ncol(Z)
  f <- function(b) {
    eta <- b[1] + drop(Z %*% b[-1])
    sum(pmax(eta, 0) - y * eta + log1p(exp(-abs(eta)))) + lam * sum(b[-1]^2) / 2
  }
  g <- function(b) {
    eta <- b[1] + drop(Z %*% b[-1])
    r <- plogis(eta) - y
    c(sum(r), drop(crossprod(Z, r)) + lam * b[-1])
  }
  opt <- optim(rep(0, p + 1), f, g, method = "BFGS",
               control = list(maxit = 5000, reltol = 1e-12))
  structure(list(coef = opt$par, mu = mu, s = s, convergence = opt$convergence),
            class = "ba_logistic")
}

.predict_logistic <- function(fit, X, type = c("prob", "link")) {
  type <- match.arg(type)
  Z <- sweep(sweep(as.matrix(X), 2, fit$mu), 2, fit$s, "/")
  eta <- fit$coef[1] + drop(Z %*% fit$coef[-1])
  if (type == "link") eta else plogis(eta)
}

#' @export
make_folds <- function(y, n_repeats = 50, n_splits = 5, seed = 42) {
  y <- as.integer(y)
  F <- matrix(0L, n_repeats, length(y))
  for (r in seq_len(n_repeats)) {
    set.seed(seed + r - 1)
    for (cl in c(0L, 1L)) {
      idx <- which(y == cl)
      idx <- idx[sample.int(length(idx))]
      F[r, idx] <- rep_len(0:(n_splits - 1), length(idx))
    }
  }
  F
}

.oof <- function(fit_fun, pred_fun, X, y, folds) {
  P <- matrix(0, nrow(folds), ncol(folds))
  for (r in seq_len(nrow(folds))) {
    for (k in unique(folds[r, ])) {
      te <- folds[r, ] == k
      m <- fit_fun(X[!te, , drop = FALSE], y[!te])
      P[r, te] <- pred_fun(m, X[te, , drop = FALSE])
    }
  }
  P
}

.boot <- function(y, P, P0 = NULL, n_boot = 2000, seed = 42) {
  set.seed(seed)
  vals <- numeric(0)
  while (length(vals) < n_boot) {
    i <- sample.int(length(y), length(y), replace = TRUE)
    if (length(unique(y[i])) < 2) next
    v <- mean(auc_rows(y[i], P[, i, drop = FALSE]))
    if (!is.null(P0)) v <- v - mean(auc_rows(y[i], P0[, i, drop = FALSE]))
    vals <- c(vals, v)
  }
  q <- unname(quantile(vals, c(0.025, 0.975)))
  list(low = q[1], high = q[2])
}

.logit_fit <- function(C) function(X, y) fit_logistic(X, y, C)
.logit_pred <- function(m, X) .predict_logistic(m, X)

#' @export
baseline_auc <- function(y, score, higher_is_positive = TRUE, n_boot = 2000, seed = 42) {
  y <- as.integer(y)
  s <- as.numeric(score)
  if (!higher_is_positive) s <- -s
  P <- matrix(s, nrow = 1)
  ci <- .boot(y, P, n_boot = n_boot, seed = seed)
  list(auc = auc_rows(y, P), ci_low = ci$low, ci_high = ci$high,
       n_pos = sum(y == 1L), n_neg = sum(y == 0L))
}

#' @export
cv_auc <- function(X, y, folds = NULL, n_repeats = 50, C = 0.1, seed = 42, n_boot = 2000) {
  d <- .as_xy(X, y); X <- d$X; y <- d$y
  folds <- if (is.null(folds)) make_folds(y, n_repeats, seed = seed) else as.matrix(folds)
  P <- .oof(.logit_fit(C), .logit_pred, X, y, folds)
  a <- auc_rows(y, P)
  ci <- .boot(y, P, n_boot = n_boot, seed = seed)
  list(auc = mean(a), auc_sd = sqrt(mean((a - mean(a))^2)), ci_low = ci$low,
       ci_high = ci$high, per_repeat = a, oof = P, n_pos = sum(y == 1L), n_neg = sum(y == 0L))
}

# stacked model: feature score + covariate (last column); positive weight only
.stacked_fit <- function(C, seed) function(X, y) {
  E <- X[, -ncol(X), drop = FALSE]; M <- X[, ncol(X), drop = FALSE]
  inner <- make_folds(y, 1, seed = seed)
  s <- numeric(length(y))
  for (k in unique(inner[1, ])) {
    te <- inner[1, ] == k
    s[te] <- .predict_logistic(fit_logistic(E[!te, , drop = FALSE], y[!te], C),
                               E[te, , drop = FALSE], "link")
  }
  feat <- fit_logistic(E, y, C)
  top <- fit_logistic(cbind(M, s), y, C = 1)
  use <- top$coef[3] > 0
  if (!use) top <- fit_logistic(M, y, C = 1)
  list(feat = feat, top = top, use = use)
}

.stacked_pred <- function(m, X) {
  M <- X[, ncol(X), drop = FALSE]
  if (!m$use) return(.predict_logistic(m$top, M))
  s <- .predict_logistic(m$feat, X[, -ncol(X), drop = FALSE], "link")
  .predict_logistic(m$top, cbind(M, s))
}

#' @export
permutation_test <- function(X, y, observed, n_perm = 1000, C = 0.1, seed = 42,
                             shuffle_cols = NULL, stacked = FALSE) {
  d <- .as_xy(X, y); X <- d$X; y <- d$y
  fit <- if (stacked) .stacked_fit(C, seed) else .logit_fit(C)
  pred <- if (stacked) .stacked_pred else .logit_pred
  null <- numeric(n_perm)
  for (k in seq_len(n_perm)) {
    set.seed(seed + 100003 * k)
    Xp <- X; yp <- y
    if (is.null(shuffle_cols)) yp <- y[sample.int(length(y))]
    else Xp[, shuffle_cols] <- X[sample.int(length(y)), shuffle_cols, drop = FALSE]
    f <- make_folds(yp, 1, seed = k - 1)
    null[k] <- auc_rows(yp, .oof(fit, pred, Xp, yp, f))
  }
  (1 + sum(null >= observed)) / (n_perm + 1)
}

#' @export
incremental_value <- function(X, y, covariate, folds = NULL, n_repeats = 50, C = 0.1,
                              seed = 42, n_boot = 2000, n_perm = 1000) {
  d <- .as_xy(X, y); X <- d$X; y <- d$y
  m <- matrix(as.numeric(covariate), ncol = 1)
  folds <- if (is.null(folds)) make_folds(y, n_repeats, seed = seed) else as.matrix(folds)
  P_m <- .oof(.logit_fit(C), .logit_pred, m, y, folds)
  Xc <- cbind(X, m)
  P_c <- .oof(.stacked_fit(C, seed), .stacked_pred, Xc, y, folds)
  a_m <- mean(auc_rows(y, P_m)); a_c <- mean(auc_rows(y, P_c))
  ci <- .boot(y, P_c, P_m, n_boot = n_boot, seed = seed)
  p <- if (n_perm > 0) permutation_test(Xc, y, a_c, n_perm, C, seed,
                                        shuffle_cols = seq_len(ncol(X)), stacked = TRUE) else NA
  list(auc_covariate = a_m, auc_combined = a_c, delta_auc = a_c - a_m,
       ci_low = ci$low, ci_high = ci$high, perm_p = p)
}

#' @export
lr_test <- function(X, y, covariates, n_components = 5) {
  d <- .as_xy(X, y); X <- d$X; y <- d$y
  Cv <- as.matrix(covariates)
  k <- min(n_components, ncol(X))
  pc <- prcomp(X, center = TRUE, scale. = TRUE)
  S <- pc$x[, seq_len(k), drop = FALSE]
  m0 <- glm(y ~ Cv, family = binomial())
  m1 <- glm(y ~ Cv + S, family = binomial())
  lr <- 2 * (as.numeric(logLik(m1)) - as.numeric(logLik(m0)))
  ve <- pc$sdev^2 / sum(pc$sdev^2)
  list(lr_stat = lr, df = k, p = pchisq(lr, k, lower.tail = FALSE),
       var_explained = sum(ve[seq_len(k)]))
}

#' @export
overlap_range <- function(y, covariate) {
  y <- as.integer(y); c <- as.numeric(covariate)
  lo <- max(min(c[y == 1L]), min(c[y == 0L]))
  hi <- min(max(c[y == 1L]), max(c[y == 0L]))
  if (lo > hi) stop("The two classes do not overlap on the covariate")
  c(lo, hi)
}

#' @export
matched_subset <- function(X, y, covariate, lo = NULL, hi = NULL, n_repeats = 50,
                           C = 0.1, seed = 42, n_boot = 2000, n_perm = 1000) {
  d <- .as_xy(X, y); X <- d$X; y <- d$y
  c <- as.numeric(covariate)
  if (is.null(lo) || is.null(hi)) { r <- overlap_range(y, c); lo <- r[1]; hi <- r[2] }
  keep <- c >= lo & c <= hi
  Xs <- X[keep, , drop = FALSE]; ys <- y[keep]; cs <- c[keep]
  res <- cv_auc(Xs, ys, n_repeats = n_repeats, C = C, seed = seed, n_boot = n_boot)
  p <- if (n_perm > 0) permutation_test(Xs, ys, res$auc, n_perm, C, seed) else NA
  ca <- auc_rows(ys, cs)
  list(range = c(lo, hi), n_pos = sum(ys == 1L), n_neg = sum(ys == 0L), auc = res$auc,
       ci_low = res$ci_low, ci_high = res$ci_high, perm_p = p,
       covariate_auc_in_subset = max(ca, 1 - ca),
       covariate_mean_pos = mean(cs[ys == 1L]), covariate_mean_neg = mean(cs[ys == 0L]))
}

#' @export
leakage_check <- function(X, y, groups, n_repeats = 10, C = 0.1, seed = 42) {
  d <- .as_xy(X, y); X <- d$X; y <- d$y
  g <- as.character(groups)
  people <- unique(g)
  y_person <- vapply(people, function(u) y[g == u][1], integer(1))
  person_auc <- function(p) {
    pm <- vapply(people, function(u) mean(p[g == u]), numeric(1))
    auc_rows(y_person, pm)
  }
  out <- list()
  for (split in c("record_wise", "person_wise")) {
    rec <- per <- numeric(n_repeats)
    for (r in seq_len(n_repeats)) {
      if (split == "record_wise") {
        f <- make_folds(y, 1, seed = seed + r - 1)[1, ]
      } else {
        fp <- make_folds(y_person, 1, seed = seed + r - 1)[1, ]
        f <- fp[match(g, people)]
      }
      p <- .oof(.logit_fit(C), .logit_pred, X, y, matrix(f, nrow = 1))[1, ]
      rec[r] <- auc_rows(y, p); per[r] <- person_auc(p)
    }
    out[[split]] <- list(record_auc = mean(rec), person_auc = mean(per),
                         person_auc_sd = sqrt(mean((per - mean(per))^2)))
  }
  out$inflation_person_auc <- out$record_wise$person_auc - out$person_wise$person_auc
  out
}
