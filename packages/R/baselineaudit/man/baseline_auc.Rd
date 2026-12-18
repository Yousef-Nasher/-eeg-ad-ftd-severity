\name{baseline_auc}
\alias{baseline_auc}
\title{AUC of a Clinical Score Alone}
\description{AUC of a raw score with no model fitting, with a bootstrap 95\% CI.}
\usage{baseline_auc(y, score, higher_is_positive = TRUE, n_boot = 2000, seed = 42)}
\arguments{
  \item{y}{0/1 class labels (1 = positive class).}
  \item{score}{numeric clinical score, one value per person.}
  \item{higher_is_positive}{\code{FALSE} when lower values mean the positive class
    (for example lower MMSE for Alzheimer's disease). Fix it in advance.}
  \item{n_boot}{number of bootstrap resamples of people.}
  \item{seed}{random seed.}
}
\value{A list with \code{auc}, \code{ci_low}, \code{ci_high}, \code{n_pos}, \code{n_neg}.}
\examples{
y <- c(1, 1, 1, 0, 0, 0)
mmse <- c(12, 18, 20, 22, 26, 19)
baseline_auc(y, mmse, higher_is_positive = FALSE, n_boot = 100)$auc
}
