\name{incremental_value}
\alias{incremental_value}
\title{Do the Features Add to the Clinical Score?}
\description{
Compares the clinical score alone (one-variable logistic regression) with a
stacked model on the same folds. In the stacked model an out-of-fold feature
score is made inside the training data and combined with the clinical score in
a two-variable logistic regression; the feature score may only enter with a
positive weight. Returns the AUC gain, a bootstrap 95\% CI and a permutation
p-value in which feature rows are shuffled while labels and score stay fixed.
}
\usage{incremental_value(X, y, covariate, folds = NULL, n_repeats = 50, C = 0.1,
                  seed = 42, n_boot = 2000, n_perm = 1000)}
\arguments{
  \item{X}{numeric matrix of features, one row per person.}
  \item{y}{0/1 class labels.}
  \item{covariate}{clinical score.}
  \item{folds}{optional fold matrix.}
  \item{n_repeats}{repeats of 5-fold cross-validation.}
  \item{C}{inverse penalty strength.}
  \item{seed}{random seed.}
  \item{n_boot}{bootstrap resamples.}
  \item{n_perm}{permutations (0 to skip).}
}
\value{A list with \code{auc_covariate}, \code{auc_combined}, \code{delta_auc},
  \code{ci_low}, \code{ci_high}, \code{perm_p}.}
\examples{
set.seed(3)
y <- rep(0:1, each = 20)
score <- y + rnorm(40)
X <- matrix(rnorm(80), 40, 2)
incremental_value(X, y, score, n_repeats = 2, n_boot = 20, n_perm = 0)$delta_auc
}
