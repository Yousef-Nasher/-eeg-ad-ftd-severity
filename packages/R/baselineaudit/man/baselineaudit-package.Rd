\name{baselineaudit-package}
\alias{baselineaudit-package}
\alias{baselineaudit}
\docType{package}
\title{Check Whether Features Beat and Add to a Clinical Baseline Score}
\description{
Person-level checks for classification studies in small clinical cohorts.
\code{\link{baseline_auc}} scores a clinical measure alone;
\code{\link{cv_auc}} gives the cross-validated AUC of a feature set;
\code{\link{incremental_value}} and \code{\link{lr_test}} test whether the
features add to the clinical measure; \code{\link{matched_subset}} repeats the
analysis in people matched on the clinical measure; \code{\link{leakage_check}}
compares record-wise with person-wise cross-validation; \code{\link{audit}}
runs the person-level checks together. The Python package of the same name
gives the same results on the same folds.
}
\author{Yousef M. Nasher, Marwan Alqumbaey}
\keyword{package}
