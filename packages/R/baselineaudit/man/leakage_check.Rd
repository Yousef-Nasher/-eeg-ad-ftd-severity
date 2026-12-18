\name{leakage_check}
\alias{leakage_check}
\title{Record-Wise Versus Person-Wise Cross-Validation}
\description{
Classifies the same records (for example EEG windows) with folds made over
records, so that one person's records can sit in training and test, and with
folds made over people. Returns record-level and person-level AUCs (person =
mean probability of that person's records) and the inflation between them.
}
\usage{leakage_check(X, y, groups, n_repeats = 10, C = 0.1, seed = 42)}
\arguments{
  \item{X}{numeric matrix, one row per record.}
  \item{y}{0/1 labels, constant within a person.}
  \item{groups}{person identifier for each record.}
  \item{n_repeats}{number of repeats.}
  \item{C}{inverse penalty strength.}
  \item{seed}{random seed.}
}
\value{A list with \code{record_wise}, \code{person_wise} and \code{inflation_person_auc}.}
\examples{
set.seed(5)
g <- rep(1:10, each = 5)
y <- rep(rep(0:1, each = 5), each = 5)
X <- matrix(rnorm(100), 50, 2) + rep(rnorm(10), each = 5)
leakage_check(X, y, g, n_repeats = 2)$inflation_person_auc
}
