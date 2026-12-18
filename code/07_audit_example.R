# Run the R version of baselineaudit on the study data (ds004504, AD vs FTD,
# 34 spectral features) and save the report.
# Needs the package: install.packages("packages/R/baselineaudit", repos = NULL, type = "source")
# Output: results/audit_ds004504_R.txt
# Usage (from the repository root): Rscript code/07_audit_example.R
library(baselineaudit)

regions <- c("frontal", "central", "temporal", "parietal", "occipital")
bands <- c("delta", "theta", "alpha", "beta", "gamma")
spectral <- c(as.vector(t(outer(regions, bands, function(r, b) paste0("relpow_", b, "_", r)))),
              "log_theta_alpha", "log_slowing_ratio", "posterior_peak_freq",
              "posterior_centroid_freq", paste0("aperiodic_exponent_", regions))

d <- read.csv("results/features_ds004504.csv")
d <- d[d$Group %in% c("A", "F"), ]
y <- as.integer(d$Group == "A")
adjust <- cbind(age = d$Age, male = as.numeric(d$Gender == "M"))

out <- capture.output(
  audit(as.matrix(d[, spectral]), y, covariate = d$MMSE, higher_is_positive = FALSE,
        adjust = adjust, n_perm = 1000))
cat(out, sep = "\n")
writeLines(out, "results/audit_ds004504_R.txt")
