\name{audit}
\alias{audit}
\alias{print.baseline_audit}
\title{Run the Person-Level Checks Together}
\description{
Answers four questions: how well does the clinical score alone separate the
classes; how well do the features alone do; do the features add to the score;
and do they work in people matched on the score?
}
\usage{
audit(X, y, covariate, higher_is_positive = TRUE, adjust = NULL, n_repeats = 50,
      C = 0.1, seed = 42, n_boot = 2000, n_perm = 1000, verbose = TRUE)
\method{print}{baseline_audit}(x, ...)
}
\arguments{
  \item{X}{numeric matrix of features, one row per person.}
  \item{y}{0/1 class labels.}
  \item{covariate}{clinical score.}
  \item{higher_is_positive}{direction of the score, fixed in advance.}
  \item{adjust}{optional extra covariates for the likelihood-ratio test.}
  \item{n_repeats}{repeats of 5-fold cross-validation.}
  \item{C}{inverse penalty strength.}
  \item{seed}{random seed.}
  \item{n_boot}{bootstrap resamples.}
  \item{n_perm}{permutations.}
  \item{verbose}{print the report.}
  \item{x}{an object returned by \code{audit}.}
  \item{...}{ignored.}
}
\value{An object of class \code{baseline_audit} (a list).}
\examples{
set.seed(6)
y <- rep(0:1, each = 20)
score <- 2 * y + rnorm(40)
X <- matrix(rnorm(120), 40, 3)
audit(X, y, score, n_repeats = 2, n_boot = 20, n_perm = 9)
}
