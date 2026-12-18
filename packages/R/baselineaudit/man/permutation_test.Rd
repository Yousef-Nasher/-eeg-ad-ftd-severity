\name{permutation_test}
\alias{permutation_test}
\title{Permutation P-Value for a Cross-Validated AUC}
\description{
With \code{shuffle_cols = NULL} the labels are permuted (is the AUC above
chance?). With column numbers, those columns are permuted across people while
labels and other columns stay fixed (do those columns add anything?). Each
permutation uses one 5-fold split, which makes the test slightly conservative.
}
\usage{permutation_test(X, y, observed, n_perm = 1000, C = 0.1, seed = 42,
                 shuffle_cols = NULL, stacked = FALSE)}
\arguments{
  \item{X}{numeric matrix, one row per person.}
  \item{y}{0/1 class labels.}
  \item{observed}{the observed AUC.}
  \item{n_perm}{number of permutations.}
  \item{C}{inverse penalty strength.}
  \item{seed}{random seed.}
  \item{shuffle_cols}{columns to permute, or \code{NULL} to permute labels.}
  \item{stacked}{use the stacked model of \code{\link{incremental_value}}
    (the last column of \code{X} is the covariate).}
}
\value{A p-value.}
\examples{
set.seed(2)
y <- rep(0:1, each = 15)
X <- matrix(rnorm(60), 30, 2)
r <- cv_auc(X, y, n_repeats = 2, n_boot = 20)
permutation_test(X, y, r$auc, n_perm = 19)
}
