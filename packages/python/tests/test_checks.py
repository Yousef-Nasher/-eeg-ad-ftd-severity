"""Behaviour of each check on simulated data with known answers."""
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

import baselineaudit as ba


def sim(n=80, signal=0.0, p=10, seed=0):
    """y balanced; covariate strongly tied to y; features carry `signal`
    independent of the covariate."""
    rng = np.random.default_rng(seed)
    y = np.r_[np.ones(n // 2), np.zeros(n - n // 2)].astype(int)
    cov = 2.0 * y + rng.normal(size=n)
    X = rng.normal(size=(n, p))
    X[:, 0] += signal * (y - 0.5) * 2
    return X, y, cov


# --- auc_rows -----------------------------------------------------------------
def test_auc_rows_matches_sklearn_with_ties():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 50)
    s = rng.integers(0, 5, 50).astype(float)          # many ties
    assert ba.auc_rows(y, s)[0] == pytest.approx(roc_auc_score(y, s))


def test_auc_rows_many_rows():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 30)
    P = rng.normal(size=(4, 30))
    expected = [roc_auc_score(y, p) for p in P]
    assert np.allclose(ba.auc_rows(y, P), expected)


# --- baseline_auc ---------------------------------------------------------------
def test_baseline_direction():
    X, y, cov = sim()
    up = ba.baseline_auc(y, cov, higher_is_positive=True, n_boot=200)
    down = ba.baseline_auc(y, cov, higher_is_positive=False, n_boot=200)
    assert up["auc"] == pytest.approx(1 - down["auc"])
    assert up["auc"] > 0.8
    assert up["ci_low"] < up["auc"] < up["ci_high"]


# --- folds ------------------------------------------------------------------------
def test_make_folds_stratified_and_reproducible():
    y = np.r_[np.ones(36), np.zeros(23)].astype(int)
    F = ba.make_folds(y, n_repeats=3, seed=7)
    assert F.shape == (3, 59)
    assert np.array_equal(F, ba.make_folds(y, n_repeats=3, seed=7))
    for r in range(3):
        for k in range(5):
            n_pos = y[F[r] == k].sum()
            assert 7 <= n_pos <= 8          # 36 positives spread over 5 folds


# --- cv_auc and permutation test ------------------------------------------------
def test_cv_auc_finds_signal():
    X, y, _ = sim(signal=2.0)
    r = ba.cv_auc(X, y, n_repeats=5, n_boot=200)
    assert r["auc"] > 0.85
    assert r["oof"].shape == (5, len(y))


def test_noise_is_not_significant():
    X, y, _ = sim(signal=0.0, seed=3)
    r = ba.cv_auc(X, y, n_repeats=5, n_boot=200)
    p = ba.permutation_test(X, y, r["auc"], n_perm=99)
    assert 0.25 < r["auc"] < 0.75
    assert p > 0.05


def test_signal_is_significant():
    X, y, _ = sim(signal=1.5, seed=4)
    r = ba.cv_auc(X, y, n_repeats=5, n_boot=200)
    assert ba.permutation_test(X, y, r["auc"], n_perm=99) < 0.05


def test_user_folds_are_used():
    X, y, _ = sim(signal=1.0)
    F = ba.make_folds(y, 4, seed=11)
    a = ba.cv_auc(X, y, folds=F, n_boot=100)["auc"]
    b = ba.cv_auc(X, y, n_repeats=4, seed=11, n_boot=100)["auc"]
    assert a == pytest.approx(b)


# --- incremental value -------------------------------------------------------------
def test_features_that_copy_the_covariate_add_nothing():
    rng = np.random.default_rng(5)
    _, y, cov = sim(seed=5)
    X = np.column_stack([cov + rng.normal(scale=0.5, size=len(y)) for _ in range(5)])
    r = ba.incremental_value(X, y, cov, n_repeats=5, n_boot=200, n_perm=0)
    assert abs(r["delta_auc"]) < 0.05


def test_independent_signal_adds_value():
    X, y, cov = sim(signal=1.5, seed=6)
    r = ba.incremental_value(X, y, cov, n_repeats=5, n_boot=200, n_perm=49)
    assert r["delta_auc"] > 0.03
    assert r["perm_p"] < 0.05


def test_lr_test_detects_signal_and_not_noise():
    Xs, y, cov = sim(signal=2.5, seed=8)
    Xn, yn, covn = sim(signal=0.0, seed=9)
    assert ba.lr_test(Xs, y, cov, n_components=3)["p"] < 0.01
    assert ba.lr_test(Xn, yn, covn, n_components=3)["p"] > 0.01


# --- matched subset ----------------------------------------------------------------
def test_overlap_range():
    y = np.array([1, 1, 1, 0, 0, 0])
    c = np.array([4, 10, 23, 18, 20, 27])
    assert ba.overlap_range(y, c) == (18.0, 23.0)


def test_no_overlap_raises():
    with pytest.raises(ValueError):
        ba.overlap_range(np.array([1, 1, 0, 0]), np.array([1, 2, 5, 6]))


def test_matched_subset_removes_covariate_signal():
    X, y, cov = sim(n=200, signal=0.0, seed=10)
    r = ba.matched_subset(X, y, cov, lo=0.5, hi=1.5, n_repeats=3, n_boot=100, n_perm=0)
    assert r["covariate_auc_in_subset"] < 0.75     # much weaker than in the full sample
    assert 0.5 <= r["range"][0] <= r["range"][1] <= 1.5


# --- leakage ------------------------------------------------------------------------
def test_leakage_check_shows_inflation():
    """People differ by a personal offset; the class has no effect. Record-wise
    CV learns the people and looks good; person-wise CV is near chance."""
    rng = np.random.default_rng(12)
    n_people, per = 30, 20
    y_person = np.r_[np.ones(15), np.zeros(15)].astype(int)
    offsets = rng.normal(scale=2.0, size=(n_people, 4))
    X = np.vstack([offsets[i] + rng.normal(scale=0.3, size=(per, 4)) for i in range(n_people)])
    y = np.repeat(y_person, per)
    g = np.repeat(np.arange(n_people), per)
    r = ba.leakage_check(X, y, g, n_repeats=3, model="forest")
    assert r["record_wise"]["person_auc"] > 0.8
    assert r["person_wise"]["person_auc"] < 0.75
    assert r["inflation_person_auc"] > 0.2


# --- input checks and audit -----------------------------------------------------------
def test_bad_inputs():
    with pytest.raises(ValueError):
        ba.cv_auc(np.zeros((5, 2)), [0, 1, 0])                 # length mismatch
    with pytest.raises(ValueError):
        ba.cv_auc(np.zeros((4, 2)), [1, 1, 1, 1])               # one class only
    X = np.ones((6, 2)); X[0, 0] = np.nan
    with pytest.raises(ValueError):
        ba.cv_auc(X, [0, 1, 0, 1, 0, 1])                        # missing values


def test_audit_runs(capsys):
    X, y, cov = sim(signal=0.0, seed=13)
    out = ba.audit(X, y, cov, n_repeats=3, n_boot=100, n_perm=19)
    assert set(out) == {"covariate_alone", "features_alone", "added_value", "lr_test", "matched"}
    text = capsys.readouterr().out
    assert "Covariate alone" in text and "Matched" in text
