\name{cv_auc}
\alias{cv_auc}
\alias{make_folds}
\alias{auc_rows}
\alias{fit_logistic}
\title{Cross-Validated AUC of a Feature Set}
\description{
\code{cv_auc} fits a standardised L2 logistic regression in stratified 5-fold
cross-validation, repeated, with one row per person, and returns the mean of
the per-repeat AUCs with a bootstrap 95\% CI. \code{make_folds} makes the
fold numbers; folds made by the Python package can be passed instead to get
the same results. \code{auc_rows} computes the AUC of each row of a matrix of
scores. \code{fit_logistic} fits the penalised logistic regression
(the penalty matches scikit-learn's \code{C}).
}
\usage{
cv_auc(X, y, folds = NULL, n_repeats = 50, C = 0.1, seed = 42, n_boot = 2000)
make_folds(y, n_repeats = 50, n_splits = 5, seed = 42)
auc_rows(y, P)
fit_logistic(X, y, C = 0.1, standardize = TRUE, penalty = TRUE)
}
\arguments{
  \item{X}{numeric matrix of features, one row per person.}
  \item{y}{0/1 class labels.}
  \item{folds}{optional integer matrix (repeats x people) of fold numbers.}
  \item{n_repeats}{number of repeats of 5-fold cross-validation.}
  \item{n_splits}{number of folds.}
  \item{C}{inverse penalty strength, as in scikit-learn.}
  \item{seed}{random seed.}
  \item{n_boot}{number of bootstrap resamples.}
  \item{P}{numeric vector or matrix (rows = repeats) of scores.}
  \item{standardize}{standardise columns before fitting.}
  \item{penalty}{use the L2 penalty.}
}
\value{\code{cv_auc}: a list with \code{auc}, \code{auc_sd}, \code{ci_low},
  \code{ci_high}, \code{per_repeat}, \code{oof} (out-of-fold probabilities),
  \code{n_pos}, \code{n_neg}. \code{make_folds}: an integer matrix.
  \code{auc_rows}: a numeric vector. \code{fit_logistic}: a fitted model.}
\examples{
set.seed(1)
y <- rep(0:1, each = 20)
X <- matrix(rnorm(80), 40, 2); X[, 1] <- X[, 1] + y
cv_auc(X, y, n_repeats = 3, n_boot = 50)$auc
}
