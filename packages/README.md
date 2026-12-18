# baselineaudit (Python and R)

A small package that runs the checks used in the paper on any classification
study with one row per person:

| Question | Function |
|---|---|
| How well does the clinical score (for example MMSE) separate the classes on its own, with no model? | `baseline_auc` |
| How well do the features do with person-wise cross-validation? Is it above chance? | `cv_auc`, `permutation_test` |
| Do the features add anything to the clinical score? | `incremental_value` (stacked model), `lr_test` |
| Do the features work in people matched on the clinical score? | `overlap_range`, `matched_subset` |
| How much does splitting records instead of people inflate the result? | `leakage_check` |
| All person-level checks with a short report | `audit` |

The Python and R versions have the same functions and defaults. Given the same
folds, they give the same AUCs (see `R/baselineaudit/tests/testthat/test-parity.R`).
The Python version reproduces the paper's numbers exactly
(`python/tests/test_paper.py`).

## Install

Python (3.9 or newer):

```bash
pip install ./packages/python            # from the repository root
```

R (4.0 or newer, base R only):

```r
install.packages("packages/R/baselineaudit", repos = NULL, type = "source")
```

## Use

Python:

```python
import pandas as pd
import baselineaudit as ba

d = pd.read_csv("results/features_ds004504.csv")
d = d[d.Group.isin(["A", "F"])]
y = (d.Group == "A").astype(int)
X = d.filter(like="relpow_")                    # your features
ba.audit(X, y, covariate=d.MMSE, higher_is_positive=False,
         adjust=d[["Age"]], n_perm=1000)
```

R:

```r
library(baselineaudit)
d <- read.csv("results/features_ds004504.csv")
d <- d[d$Group %in% c("A", "F"), ]
y <- as.integer(d$Group == "A")
X <- as.matrix(d[, grep("^relpow_", names(d))])
audit(X, y, covariate = d$MMSE, higher_is_positive = FALSE, adjust = d$Age)
```

Output on the study data (`code/07_audit_example.py`, 34 spectral features,
AD vs FTD, 1,000 permutations):

```
Baseline audit
  Covariate alone (no fitting):  AUC 0.81 (0.69 to 0.91)
  Features alone (person-wise):  AUC 0.55 (0.40 to 0.69), p = 0.294
  Added to covariate:            dAUC -0.006 (-0.025 to +0.009), p = 0.544
  Likelihood-ratio test:         chi2 8.1 (df 5), p = 0.151
  Matched on covariate 18 to 23 (23/14): AUC 0.40 (0.26 to 0.56), p = 0.713
```

The R version (`code/07_audit_example.R`) uses its own random folds and gives
the same conclusions (AUC 0.55, dAUC -0.009, matched AUC 0.42); with the same
folds the two versions agree.

Set `higher_is_positive` before looking at the data (for MMSE, lower values
mean more impairment, so `False` when the positive class is the more impaired
group).

## Tests

```bash
pip install "./packages/python[test]" && pytest packages/python/tests
Rscript -e 'testthat::test_local("packages/R/baselineaudit")'
```

Both run automatically on GitHub for every push and pull request
(`.github/workflows/tests.yml`). The shared test data (the 59 AD and FTD
patients with 34 spectral features, the folds and the expected values) are
made by `packages/make_fixtures.py`.

## What it does not do

- It does not remove confounds from features; it tests whether features add
  information beyond a clinical score.
- It is not a test of whether a trained model's predictions depend on a
  confounder; for that, see the partial confounder test in `mlconfound`
  (Spisak, GigaScience 2022).
- Results from small samples are uncertain; read the confidence intervals,
  not only the point estimates.
