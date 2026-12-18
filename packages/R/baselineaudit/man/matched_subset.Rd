\name{matched_subset}
\alias{matched_subset}
\alias{overlap_range}
\title{Features in People Matched on the Clinical Score}
\description{
\code{overlap_range} gives the range of the score that both classes share
(maximum of the minima to minimum of the maxima). \code{matched_subset}
repeats the feature-only analysis in people inside that range (or in
\code{[lo, hi]}).
}
\usage{
matched_subset(X, y, covariate, lo = NULL, hi = NULL, n_repeats = 50, C = 0.1,
               seed = 42, n_boot = 2000, n_perm = 1000)
overlap_range(y, covariate)
}
\arguments{
  \item{X}{numeric matrix of features.}
  \item{y}{0/1 class labels.}
  \item{covariate}{clinical score.}
  \item{lo, hi}{optional range limits.}
  \item{n_repeats}{repeats of 5-fold cross-validation.}
  \item{C}{inverse penalty strength.}
  \item{seed}{random seed.}
  \item{n_boot}{bootstrap resamples.}
  \item{n_perm}{permutations (0 to skip).}
}
\value{\code{matched_subset}: a list with the range, class sizes, AUC, CI,
  p-value and the score's own AUC inside the subset. \code{overlap_range}: a
  length-2 vector.}
\examples{
overlap_range(c(1, 1, 1, 0, 0, 0), c(4, 10, 23, 18, 20, 27))
}
