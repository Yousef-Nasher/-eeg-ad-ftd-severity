"""baselineaudit: does a feature set beat, and add to, a clinical baseline score?

Person-level checks used in Nasher & Alqumbaey (EEG, dementia severity and
Alzheimer's disease versus frontotemporal dementia):

- baseline_auc       AUC of a clinical score alone, no model fitting
- cv_auc             cross-validated AUC of the features (person-wise)
- permutation_test   permutation p-value for a cross-validated AUC
- incremental_value  gain of features over the clinical score (stacked model)
- lr_test            likelihood-ratio test of feature components
- matched_subset     features in people matched on the clinical score
- leakage_check      record-wise versus person-wise cross-validation
- audit              all of the above, with a short report
"""
from .audit import audit, report
from .core import (auc_rows, baseline_auc, cv_auc, incremental_value, leakage_check,
                   lr_test, make_folds, matched_subset, overlap_range, permutation_test)

__version__ = "0.1.0"
__all__ = ["audit", "report", "auc_rows", "baseline_auc", "cv_auc", "incremental_value",
           "leakage_check", "lr_test", "make_folds", "matched_subset", "overlap_range",
           "permutation_test"]
