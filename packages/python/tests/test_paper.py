"""The package must reproduce the numbers reported in the paper (ds004504, AD vs FTD).

Reference values come from results/ of the analysis scripts (code/03_analysis.py).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import baselineaudit as ba

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def cohort():
    d = pd.read_csv(DATA / "ds004504_ad_ftd.csv")
    feats = [c for c in d.columns if c not in ("participant_id", "Group", "Gender", "Age", "MMSE")]
    y = (d.Group == "A").astype(int).to_numpy()
    sex = (d.Gender == "M").astype(float).to_numpy()
    return d[feats].to_numpy(float), y, d.MMSE.to_numpy(float), d.Age.to_numpy(float), sex


def test_cohort_shape(cohort):
    X, y, M, _, _ = cohort
    assert X.shape == (59, 34)
    assert y.sum() == 36 and (1 - y).sum() == 23


def test_mmse_alone(cohort):
    X, y, M, _, _ = cohort
    r = ba.baseline_auc(y, M, higher_is_positive=False)
    assert r["auc"] == pytest.approx(0.8061594, abs=1e-6)
    assert r["ci_low"] == pytest.approx(0.6884539, abs=1e-6)
    assert r["ci_high"] == pytest.approx(0.9065498, abs=1e-6)


def test_eeg_alone(cohort):
    X, y, _, _, _ = cohort
    r = ba.cv_auc(X, y)
    assert r["auc"] == pytest.approx(0.5530918, abs=1e-6)
    assert r["ci_low"] == pytest.approx(0.4044126, abs=1e-6)
    assert r["ci_high"] == pytest.approx(0.6870516, abs=1e-6)


def test_eeg_adds_nothing_to_mmse(cohort):
    X, y, M, _, _ = cohort
    r = ba.incremental_value(X, y, M, n_perm=0)
    assert r["auc_covariate"] == pytest.approx(0.7910749, abs=1e-6)
    assert r["delta_auc"] == pytest.approx(-0.0062319, abs=1e-6)
    assert r["ci_low"] < 0 < r["ci_high"]


def test_lr_test(cohort):
    X, y, M, age, sex = cohort
    r = ba.lr_test(X, y, np.column_stack([M, age, sex]))
    assert r["lr_stat"] == pytest.approx(8.0888019, abs=1e-5)
    assert r["p"] == pytest.approx(0.1514090, abs=1e-5)


def test_mmse_matched(cohort):
    X, y, M, _, _ = cohort
    r = ba.matched_subset(X, y, M, n_perm=0)
    assert r["range"] == (18.0, 23.0)
    assert (r["n_pos"], r["n_neg"]) == (23, 14)
    assert r["auc"] == pytest.approx(0.4047205, abs=1e-6)
    assert r["covariate_auc_in_subset"] == pytest.approx(0.5015528, abs=1e-6)


def test_folds_file_matches(cohort):
    """The shared folds file (used by the R tests) equals make_folds()."""
    _, y, _, _, _ = cohort
    F = pd.read_csv(DATA / "folds_ds004504.csv", header=None).to_numpy()
    assert np.array_equal(F, ba.make_folds(y, 50, seed=42))
