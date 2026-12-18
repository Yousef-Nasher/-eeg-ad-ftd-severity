"""Core checks.

Every function works on one row per person. y is 0/1 (1 = the positive class),
X is a 2-D array of features, `covariate` is a 1-D clinical score (for example
MMSE). All cross-validation is stratified 5-fold, repeated, with the folds
fixed by a seed so results can be reproduced exactly.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

__all__ = ["auc_rows", "make_folds", "baseline_auc", "cv_auc", "permutation_test",
           "incremental_value", "lr_test", "overlap_range", "matched_subset",
           "leakage_check"]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _as_xy(X, y):
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    y = np.asarray(y).astype(int).ravel()
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"X has {X.shape[0]} rows but y has {y.shape[0]}")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("y must contain both classes, coded 0 and 1")
    if not np.isfinite(X).all():
        raise ValueError("X contains missing or infinite values")
    return X, y


def logistic(C=0.1):
    """Standardise, then L2 logistic regression with a fixed penalty."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def auc_rows(y, P):
    """AUC of each row of P (repeats x people). Ties count one half."""
    y = np.asarray(y).astype(int)
    P = np.atleast_2d(np.asarray(P, dtype=float))
    r = stats.rankdata(P, axis=1)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return (r[:, y == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def _boot(y, P, P0=None, n_boot=2000, seed=42):
    """Bootstrap people; mean per-repeat AUC (or the difference P - P0)."""
    rng = np.random.default_rng(seed)
    vals = []
    while len(vals) < n_boot:
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        v = auc_rows(y[i], P[:, i]).mean()
        if P0 is not None:
            v -= auc_rows(y[i], P0[:, i]).mean()
        vals.append(v)
    vals = np.asarray(vals)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi), vals


def make_folds(y, n_repeats=50, n_splits=5, seed=42):
    """Fold number (0..n_splits-1) of each person for each repeat.

    Repeat r uses StratifiedKFold(shuffle=True, random_state=seed + r).
    Returns an int array (n_repeats, n). Save it to share folds with the R version.
    """
    y = np.asarray(y).astype(int)
    F = np.zeros((n_repeats, len(y)), dtype=int)
    for r in range(n_repeats):
        cv = StratifiedKFold(n_splits, shuffle=True, random_state=seed + r)
        for k, (_, test) in enumerate(cv.split(np.zeros(len(y)), y)):
            F[r, test] = k
    return F


def _oof(est, X, y, folds):
    """Out-of-fold P(class 1) for every repeat: (repeats, n)."""
    P = np.zeros(folds.shape, dtype=float)
    for r in range(folds.shape[0]):
        for k in np.unique(folds[r]):
            test = folds[r] == k
            m = clone(est).fit(X[~test], y[~test])
            P[r, test] = m.predict_proba(X[test])[:, 1]
    return P


class StackedWithCovariate(BaseEstimator, ClassifierMixin):
    """Feature score + covariate, so that many weak features cannot dilute it.

    Columns: features first, covariate last. Inside the training data an
    out-of-fold feature score is made (inner stratified 5-fold CV); a
    two-variable logistic regression combines the covariate with that score.
    The feature score may only enter with a positive weight; otherwise the
    covariate is used alone."""

    def __init__(self, C=0.1, seed=42):
        self.C = C
        self.seed = seed

    def fit(self, X, y):
        X = np.asarray(X, float)
        E, M = X[:, :-1], X[:, -1:]
        inner = StratifiedKFold(5, shuffle=True, random_state=self.seed)
        s = np.zeros(len(y))
        for tr, te in inner.split(E, y):
            s[te] = logistic(self.C).fit(E[tr], y[tr]).decision_function(E[te])
        self.feat_ = logistic(self.C).fit(E, y)
        self.top_ = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
        self.top_.fit(np.c_[M, s], y)
        self.use_features_ = self.top_[-1].coef_[0, 1] > 0
        if not self.use_features_:
            self.top_ = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
            self.top_.fit(M, y)
        self.classes_ = self.top_.classes_
        return self

    def predict_proba(self, X):
        X = np.asarray(X, float)
        if not self.use_features_:
            return self.top_.predict_proba(X[:, -1:])
        s = self.feat_.decision_function(X[:, :-1])
        return self.top_.predict_proba(np.c_[X[:, -1:], s])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


# ---------------------------------------------------------------------------
# public checks
# ---------------------------------------------------------------------------
def baseline_auc(y, score, higher_is_positive=True, n_boot=2000, seed=42):
    """AUC of a raw score with no model fitting, with a bootstrap 95% CI.

    Set higher_is_positive=False when lower values mean the positive class
    (for example lower MMSE for Alzheimer's disease). Choose the direction
    before looking at the data."""
    y = np.asarray(y).astype(int)
    s = np.asarray(score, dtype=float).ravel()
    if not higher_is_positive:
        s = -s
    P = s[None, :]
    lo, hi, _ = _boot(y, P, n_boot=n_boot, seed=seed)
    return {"auc": float(auc_rows(y, P)[0]), "ci_low": lo, "ci_high": hi,
            "n_pos": int(y.sum()), "n_neg": int((1 - y).sum())}


def cv_auc(X, y, folds=None, n_repeats=50, C=0.1, seed=42, n_boot=2000, estimator=None):
    """Cross-validated AUC: mean of per-repeat AUCs, with a bootstrap 95% CI.

    folds: optional (repeats, n) fold numbers, for example from make_folds()
    or from the R version. estimator: optional scikit-learn classifier
    (default: standardise + L2 logistic regression with C)."""
    X, y = _as_xy(X, y)
    folds = make_folds(y, n_repeats, seed=seed) if folds is None else np.asarray(folds, int)
    est = logistic(C) if estimator is None else estimator
    P = _oof(est, X, y, folds)
    a = auc_rows(y, P)
    lo, hi, _ = _boot(y, P, n_boot=n_boot, seed=seed)
    return {"auc": float(a.mean()), "auc_sd": float(a.std()), "ci_low": lo, "ci_high": hi,
            "per_repeat": a, "oof": P, "n_pos": int(y.sum()), "n_neg": int((1 - y).sum())}


def permutation_test(X, y, observed, n_perm=1000, C=0.1, seed=42, shuffle_cols=None,
                     estimator=None, n_jobs=1):
    """Permutation p-value for a cross-validated AUC.

    shuffle_cols=None permutes the labels (is the AUC above chance?).
    shuffle_cols=[...] permutes those columns across people while labels and
    other columns stay fixed (do those columns add anything?).
    Each permutation uses one 5-fold split (slightly conservative)."""
    from joblib import Parallel, delayed

    X, y = _as_xy(X, y)
    est = logistic(C) if estimator is None else estimator

    def one(k):
        rng = np.random.default_rng(seed + 100003 * (k + 1))
        Xp, yp = X.copy(), y.copy()
        if shuffle_cols is None:
            yp = rng.permutation(y)
        else:
            Xp[:, shuffle_cols] = Xp[rng.permutation(len(y))][:, shuffle_cols]
        f = make_folds(yp, 1, seed=k)
        return auc_rows(yp, _oof(est, Xp, yp, f))[0]

    null = np.asarray(Parallel(n_jobs=n_jobs)(delayed(one)(k) for k in range(n_perm)))
    return float((1 + (null >= observed).sum()) / (n_perm + 1))


def incremental_value(X, y, covariate, folds=None, n_repeats=50, C=0.1, seed=42,
                      n_boot=2000, n_perm=1000, n_jobs=1):
    """Do the features add to the covariate?

    Compares covariate alone (one-variable logistic regression) with a
    stacked model (feature score + covariate) on the same folds. Returns the
    AUC gain, its bootstrap 95% CI and a permutation p-value in which the
    feature rows are shuffled while labels and covariate stay fixed."""
    X, y = _as_xy(X, y)
    m = np.asarray(covariate, dtype=float).reshape(-1, 1)
    folds = make_folds(y, n_repeats, seed=seed) if folds is None else np.asarray(folds, int)
    P_m = _oof(logistic(C), m, y, folds)
    Xc = np.hstack([X, m])
    stacked = StackedWithCovariate(C=C, seed=seed)
    P_c = _oof(stacked, Xc, y, folds)
    a_m, a_c = auc_rows(y, P_m).mean(), auc_rows(y, P_c).mean()
    lo, hi, _ = _boot(y, P_c, P_m, n_boot=n_boot, seed=seed)
    p = (permutation_test(Xc, y, a_c, n_perm=n_perm, C=C, seed=seed,
                          shuffle_cols=list(range(X.shape[1])), estimator=stacked,
                          n_jobs=n_jobs) if n_perm else np.nan)
    return {"auc_covariate": float(a_m), "auc_combined": float(a_c),
            "delta_auc": float(a_c - a_m), "ci_low": lo, "ci_high": hi, "perm_p": p}


def lr_test(X, y, covariates, n_components=5):
    """Likelihood-ratio test: does adding the first principal components of X
    to a logistic regression on the covariates improve the fit?"""
    import statsmodels.api as sm

    X, y = _as_xy(X, y)
    Cv = np.asarray(covariates, dtype=float)
    Cv = Cv[:, None] if Cv.ndim == 1 else Cv
    Z = StandardScaler().fit_transform(X)
    k = min(n_components, X.shape[1])
    pcs = PCA(k, random_state=0).fit(Z)
    m0 = sm.Logit(y, sm.add_constant(Cv)).fit(disp=0)
    m1 = sm.Logit(y, sm.add_constant(np.hstack([Cv, pcs.transform(Z)]))).fit(disp=0)
    lr = 2 * (m1.llf - m0.llf)
    return {"lr_stat": float(lr), "df": int(k), "p": float(stats.chi2.sf(lr, k)),
            "var_explained": float(pcs.explained_variance_ratio_.sum()),
            "pseudo_r2_base": float(m0.prsquared), "pseudo_r2_full": float(m1.prsquared)}


def overlap_range(y, covariate):
    """Range of the covariate shared by both classes: [max of minima, min of maxima]."""
    y = np.asarray(y).astype(int)
    c = np.asarray(covariate, dtype=float)
    lo = max(c[y == 1].min(), c[y == 0].min())
    hi = min(c[y == 1].max(), c[y == 0].max())
    if lo > hi:
        raise ValueError("The two classes do not overlap on the covariate")
    return float(lo), float(hi)


def matched_subset(X, y, covariate, lo=None, hi=None, n_repeats=50, C=0.1, seed=42,
                   n_boot=2000, n_perm=1000, n_jobs=1):
    """Repeat the feature-only analysis in people whose covariate lies in the
    range both classes share (or in [lo, hi] if given)."""
    X, y = _as_xy(X, y)
    c = np.asarray(covariate, dtype=float)
    if lo is None or hi is None:
        lo, hi = overlap_range(y, c)
    keep = (c >= lo) & (c <= hi)
    Xs, ys, cs = X[keep], y[keep], c[keep]
    res = cv_auc(Xs, ys, n_repeats=n_repeats, C=C, seed=seed, n_boot=n_boot)
    p = (permutation_test(Xs, ys, res["auc"], n_perm=n_perm, C=C, seed=seed, n_jobs=n_jobs)
         if n_perm else np.nan)
    cov = baseline_auc(ys, cs, higher_is_positive=True, n_boot=n_boot, seed=seed)
    cov_auc = max(cov["auc"], 1 - cov["auc"])
    return {"range": (lo, hi), "n_pos": int(ys.sum()), "n_neg": int((1 - ys).sum()),
            "auc": res["auc"], "ci_low": res["ci_low"], "ci_high": res["ci_high"],
            "perm_p": p, "covariate_auc_in_subset": float(cov_auc),
            "covariate_mean_pos": float(cs[ys == 1].mean()),
            "covariate_mean_neg": float(cs[ys == 0].mean())}


def leakage_check(X, y, groups, n_repeats=10, model="logistic", C=0.1, seed=42):
    """Compare record-wise CV (records of one person can sit in training and
    test) with person-wise CV (grouped by person), on the same features.

    X, y, groups have one row per record (for example per EEG window).
    Returns record-level and person-level AUCs (person = mean probability)."""
    X, y = _as_xy(X, y)
    g = np.asarray(groups)
    est = (RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed)
           if model == "forest" else logistic(C))
    out = {}
    for split in ["record_wise", "person_wise"]:
        rec, per = [], []
        for r in range(n_repeats):
            if split == "record_wise":
                cv = StratifiedKFold(5, shuffle=True, random_state=seed + r).split(X, y)
            else:
                cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed + r).split(X, y, g)
            p = np.zeros(len(y))
            for tr, te in cv:
                p[te] = clone(est).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            rec.append(auc_rows(y, p[None])[0])
            ug = np.unique(g)
            pm = np.array([p[g == u].mean() for u in ug])
            ym = np.array([y[g == u][0] for u in ug])
            per.append(auc_rows(ym, pm[None])[0])
        out[split] = {"record_auc": float(np.mean(rec)), "person_auc": float(np.mean(per)),
                      "person_auc_sd": float(np.std(per))}
    out["inflation_person_auc"] = out["record_wise"]["person_auc"] - out["person_wise"]["person_auc"]
    return out
