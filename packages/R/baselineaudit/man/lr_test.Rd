\name{lr_test}
\alias{lr_test}
\title{Likelihood-Ratio Test of Feature Components}
\description{Does adding the first principal components of the features to a
logistic regression on the covariates improve the fit?}
\usage{lr_test(X, y, covariates, n_components = 5)}
\arguments{
  \item{X}{numeric matrix of features.}
  \item{y}{0/1 class labels.}
  \item{covariates}{vector or matrix of covariates (for example MMSE, age, sex).}
  \item{n_components}{number of principal components to add.}
}
\value{A list with \code{lr_stat}, \code{df}, \code{p}, \code{var_explained}.}
\examples{
set.seed(4)
y <- rep(0:1, each = 20)
lr_test(matrix(rnorm(160), 40, 4), y, y + rnorm(40), n_components = 2)$p
}
