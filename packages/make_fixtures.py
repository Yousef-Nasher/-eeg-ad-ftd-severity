"""Write the shared test data used by the Python and R test suites.

The data are the 59 AD and FTD patients of ds004504 with their 34 spectral
EEG features (from results/features_ds004504.csv). The folds and expected
values come from the Python package, so the R tests can check that R gives
the same answers on the same folds.

Usage (from the repository root):  python packages/make_fixtures.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import baselineaudit as ba

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / "packages/python/tests/data"
R = ROOT / "packages/R/baselineaudit/tests/testthat/data"

BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
REGIONS = ["frontal", "central", "temporal", "parietal", "occipital"]
SPECTRAL = ([f"relpow_{b}_{r}" for r in REGIONS for b in BANDS]
            + ["log_theta_alpha", "log_slowing_ratio", "posterior_peak_freq",
               "posterior_centroid_freq"] + [f"aperiodic_exponent_{r}" for r in REGIONS])

f = pd.read_csv(ROOT / "results/features_ds004504.csv")
d = f[f.Group.isin(["A", "F"])].reset_index(drop=True)
d = d[["participant_id", "Group", "Gender", "Age", "MMSE"] + SPECTRAL]
y = (d.Group == "A").astype(int).to_numpy()
X = d[SPECTRAL].to_numpy(float)
M = d.MMSE.to_numpy(float)
sex = (d.Gender == "M").astype(float).to_numpy()

folds = ba.make_folds(y, n_repeats=50, seed=42)
cv = ba.cv_auc(X, y, folds=folds)
expected = {
    "baseline_auc_mmse": ba.baseline_auc(y, M, higher_is_positive=False)["auc"],
    "cv_auc_spectral": cv["auc"],
    "cv_auc_per_repeat": cv["per_repeat"].tolist(),
    "cv_auc_mmse_only": ba.cv_auc(M, y, folds=folds)["auc"],
    "lr_test_stat": ba.lr_test(X, y, np.column_stack([M, d.Age, sex]))["lr_stat"],
    "overlap_range": list(ba.overlap_range(y, M)),
}
for out in [PY, R]:
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "ds004504_ad_ftd.csv", index=False)
    pd.DataFrame(folds).to_csv(out / "folds_ds004504.csv", index=False, header=False)
    (out / "expected_python.json").write_text(json.dumps(expected, indent=1))
print({k: v for k, v in expected.items() if k != "cv_auc_per_repeat"})
