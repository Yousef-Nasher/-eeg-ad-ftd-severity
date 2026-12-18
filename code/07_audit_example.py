"""Run the baselineaudit package on the study data (ds004504, AD vs FTD,
34 spectral features) and save the report.

Needs the package:  pip install ./packages/python
Output: results/audit_ds004504_python.txt
Usage:  python code/07_audit_example.py
"""
import contextlib
import io

import pandas as pd

import baselineaudit as ba
from config import RESULTS

SPECTRAL = ([f"relpow_{b}_{r}" for r in ["frontal", "central", "temporal", "parietal", "occipital"]
             for b in ["delta", "theta", "alpha", "beta", "gamma"]]
            + ["log_theta_alpha", "log_slowing_ratio", "posterior_peak_freq",
               "posterior_centroid_freq"]
            + [f"aperiodic_exponent_{r}" for r in ["frontal", "central", "temporal",
                                                   "parietal", "occipital"]])

d = pd.read_csv(RESULTS / "features_ds004504.csv")
d = d[d.Group.isin(["A", "F"])].reset_index(drop=True)
y = (d.Group == "A").astype(int)
adjust = pd.DataFrame({"age": d.Age, "male": (d.Gender == "M").astype(float)})

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    ba.audit(d[SPECTRAL], y, covariate=d.MMSE, higher_is_positive=False,
             adjust=adjust, n_perm=1000, n_jobs=-1)
text = buf.getvalue()
print(text)
(RESULTS / "audit_ds004504_python.txt").write_text(text)
