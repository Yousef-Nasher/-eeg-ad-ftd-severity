"""Does EEG separate Alzheimer's disease (AD) from frontotemporal dementia (FTD)
beyond what dementia severity (MMSE) already explains?

Every subject is one row, so cross-validation is subject-wise by construction.
Scaling and confound regression are fit on the training folds only.

AUC reporting: each model is run with 5-fold CV repeated 50 times. The point
estimate is the mean of the 50 per-repeat AUCs. The 95% CI comes from a
subject bootstrap (2,000 resamples) of that same mean.

Outputs (results/): model_auc_<ds>.csv, incremental_<ds>.csv, nested_lr_<ds>.csv,
univariate_<ds>.csv, severity_<ds>.json, oof_<ds>.csv, summary.json
Usage: python code/03_analysis.py
"""
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression, RidgeCV
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

from config import (BANDS, LONG_RECORDING_S, MATCH_MMSE_RANGE, MIN_WINDOWS,
                    N_BOOT, N_PERMUTATIONS, N_REPEATS, RANDOM_SEED, REGIONS,
                    RESULTS)

SPECTRAL = ([f"relpow_{b}_{r}" for r in REGIONS for b in BANDS]
            + ["log_theta_alpha", "log_slowing_ratio",
               "posterior_peak_freq", "posterior_centroid_freq"]
            + [f"aperiodic_exponent_{r}" for r in REGIONS])
CONNECTIVITY = [f"wpli_{b}_{r}" for b in BANDS for r in ["global", *REGIONS]]
COMPLEXITY = [f"{m}_{r}" for m in ["spec_entropy", "perm_entropy",
                                   "hjorth_mobility", "hjorth_complexity"]
              for r in REGIONS]
# spectral features below 13 Hz only (less sensitive to scalp muscle activity)
SPECTRAL_LOW = ([f"relpow_{b}_{r}" for r in REGIONS for b in ["delta", "theta", "alpha"]]
                + ["log_theta_alpha", "posterior_peak_freq", "posterior_centroid_freq"])
FEATURE_SETS = {"spectral": SPECTRAL, "connectivity": CONNECTIVITY,
                "complexity": COMPLEXITY,
                "all": SPECTRAL + CONNECTIVITY + COMPLEXITY}


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------
class ConfoundRegressor(BaseEstimator, TransformerMixin):
    """Regress the last `n_conf` columns out of all other columns.
    Fit on the training fold only; returns the residualised features."""

    def __init__(self, n_conf=1):
        self.n_conf = n_conf

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.lr_ = LinearRegression().fit(X[:, -self.n_conf:], X[:, :-self.n_conf])
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        return X[:, :-self.n_conf] - self.lr_.predict(X[:, -self.n_conf:])


def logit():
    # L2 logistic regression, fixed penalty (C = 0.1), chosen before analysis
    return LogisticRegression(C=0.1, max_iter=5000)


def model(kind="plain", n_conf=1):
    if kind == "plain":
        return make_pipeline(StandardScaler(), logit())
    return make_pipeline(ConfoundRegressor(n_conf), StandardScaler(), logit())


class StackedEEGMMSE(BaseEstimator, ClassifierMixin):
    """EEG score + MMSE, without letting many EEG features dilute MMSE.

    Columns: EEG features first, MMSE last. Inside the training data an
    out-of-fold EEG score is made (inner 5-fold CV); a 2-variable logistic
    regression then combines MMSE with that score. The EEG score may only
    enter with a positive weight. Test subjects get the EEG
    score from the EEG model fit on all training data."""

    def fit(self, X, y):
        X = np.asarray(X, float)
        E, M = X[:, :-1], X[:, -1:]
        inner = StratifiedKFold(5, shuffle=True, random_state=RANDOM_SEED)
        s = cross_val_predict(model(), E, y, cv=inner, method="decision_function")
        self.eeg_ = model().fit(E, y)
        self.top_ = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
        self.top_.fit(np.c_[M, s], y)
        # the EEG score may only add information: if its weight comes out
        # negative (a reversed, below-chance score), MMSE is used alone
        self.use_eeg_ = self.top_[-1].coef_[0, 1] > 0
        if not self.use_eeg_:
            self.top_ = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
            self.top_.fit(M, y)
        self.classes_ = self.top_.classes_
        return self

    def predict_proba(self, X):
        X = np.asarray(X, float)
        if not self.use_eeg_:
            return self.top_.predict_proba(X[:, -1:])
        s = self.eeg_.decision_function(X[:, :-1])
        return self.top_.predict_proba(np.c_[X[:, -1:], s])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


def forest():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                  random_state=RANDOM_SEED, n_jobs=1)


# --------------------------------------------------------------------------
# AUC helpers
# --------------------------------------------------------------------------
def auc_rows(y, P):
    """AUC for each row of P (repeats x subjects); ties count one half."""
    P = np.atleast_2d(P)
    r = stats.rankdata(P, axis=1)
    n1 = int(y.sum()); n0 = len(y) - n1
    return (r[:, y == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot_ci(y, P, P0=None, n=N_BOOT, seed=RANDOM_SEED):
    """Subject bootstrap of the mean per-repeat AUC (or of the AUC difference
    P - P0). Returns (low, high, share of resamples <= 0)."""
    rng = np.random.default_rng(seed)
    vals = []
    while len(vals) < n:
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        v = auc_rows(y[i], P[:, i]).mean()
        if P0 is not None:
            v -= auc_rows(y[i], P0[:, i]).mean()
        vals.append(v)
    vals = np.array(vals)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return lo, hi, float((vals <= 0).mean())


def repeated_cv(est, X, y, n_repeats=N_REPEATS, seed=RANDOM_SEED):
    """Out-of-fold P(class 1) for every repeat: array (repeats, subjects)."""
    P = np.zeros((n_repeats, len(y)))
    for r in range(n_repeats):
        cv = StratifiedKFold(5, shuffle=True, random_state=seed + r)
        P[r] = cross_val_predict(clone(est), X, y, cv=cv, method="predict_proba")[:, 1]
    return P


def _one_perm(est, X, y, k, shuffle_cols, seed):
    rng = np.random.default_rng(seed + 100003 * (k + 1))
    Xp, yp = X.copy(), y.copy()
    if shuffle_cols is None:
        yp = rng.permutation(y)
    else:
        Xp[:, shuffle_cols] = Xp[rng.permutation(len(y))][:, shuffle_cols]
    cv = StratifiedKFold(5, shuffle=True, random_state=k)
    p = cross_val_predict(clone(est), Xp, yp, cv=cv, method="predict_proba")[:, 1]
    return auc_rows(yp, p)[0]


def perm_test(est, X, y, observed, shuffle_cols=None, n=N_PERMUTATIONS,
              seed=RANDOM_SEED):
    """Permutation p-value.

    shuffle_cols=None: labels are permuted (is the AUC above chance?).
    shuffle_cols=list: those columns are permuted across subjects, labels and
    other columns stay fixed (does that block add anything?).
    Each permutation uses one 5-fold split, so the null is wider than the
    50-repeat observed mean: the test is slightly conservative.
"""
    null = Parallel(n_jobs=-1)(delayed(_one_perm)(est, X, y, k, shuffle_cols, seed)
                               for k in range(n))
    null = np.array(null)
    return float((1 + (null >= observed).sum()) / (n + 1))


def row(ds, task, subset, name, y, P, perm_p=np.nan, fs=""):
    a = auc_rows(y, P)
    lo, hi, _ = boot_ci(y, P)
    return {"dataset": ds, "task": task, "subset": subset, "features": fs,
            "model": name, "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
            "auc": a.mean(), "auc_sd_repeats": a.std(), "ci_low": lo,
            "ci_high": hi, "perm_p": perm_p}


# --------------------------------------------------------------------------
# analyses
# --------------------------------------------------------------------------
def design(d, pos, neg):
    d = d[d.Group.isin([pos, neg])].reset_index(drop=True)
    y = (d.Group == pos).astype(int).to_numpy()
    sex = (d.Gender == "M").astype(float).to_numpy()[:, None]
    return d, y, d[["MMSE"]].to_numpy(float), d[["Age"]].to_numpy(float), sex


def ad_vs_ftd(df, ds, subset="all", n_perm=N_PERMUTATIONS):
    """Main analysis: AD vs FTD for every feature set."""
    d, y, M, A, S = design(df, "A", "F")
    rows, inc, oof = [], [], {"participant_id": d.participant_id,
                              "Group": d.Group, "MMSE": d.MMSE}
    print(f"  [{ds} | {subset}] AD n={y.sum()}, FTD n={(1 - y).sum()}")

    # clinical references
    mm = -M[:, 0][None, :]                       # raw score, lower MMSE -> AD
    rows.append(row(ds, "AD_vs_FTD", subset, "MMSE raw score (no fitting)", y, mm))
    P_m = repeated_cv(model(), M, y)
    rows.append(row(ds, "AD_vs_FTD", subset, "MMSE only", y, P_m,
                    perm_test(model(), M, y, auc_rows(y, P_m).mean(), n=n_perm)))
    P_as = repeated_cv(model(), np.hstack([A, S]), y)
    rows.append(row(ds, "AD_vs_FTD", subset, "Age + sex only", y, P_as))
    oof["MMSE only"] = P_m.mean(0)

    for fs, cols in FEATURE_SETS.items():
        E = d[cols].to_numpy(float)
        # EEG only
        P_e = repeated_cv(model(), E, y)
        obs = auc_rows(y, P_e).mean()
        rows.append(row(ds, "AD_vs_FTD", subset, "EEG only", y, P_e,
                        perm_test(model(), E, y, obs, n=n_perm), fs))
        oof[f"EEG only ({fs})"] = P_e.mean(0)
        # EEG with MMSE, age and sex regressed out inside each training fold
        X_r = np.hstack([E, M, A, S])
        P_r = repeated_cv(model("resid", 3), X_r, y)
        rows.append(row(ds, "AD_vs_FTD", subset, "EEG, MMSE+age+sex regressed out",
                        y, P_r, perm_test(model("resid", 3), X_r, y,
                                          auc_rows(y, P_r).mean(), n=n_perm), fs))
        # EEG score + MMSE (stacked), and the gain over MMSE alone
        X_em = np.hstack([E, M])
        P_em = repeated_cv(StackedEEGMMSE(), X_em, y)
        rows.append(row(ds, "AD_vs_FTD", subset, "EEG score + MMSE", y, P_em, fs=fs))
        d_obs = auc_rows(y, P_em).mean() - auc_rows(y, P_m).mean()
        lo, hi, p_le0 = boot_ci(y, P_em, P_m)
        p_inc = perm_test(StackedEEGMMSE(), X_em, y, auc_rows(y, P_em).mean(),
                          shuffle_cols=list(range(E.shape[1])), n=n_perm)
        inc.append({"dataset": ds, "subset": subset, "features": fs,
                    "auc_eeg_plus_mmse": auc_rows(y, P_em).mean(),
                    "auc_mmse_only": auc_rows(y, P_m).mean(),
                    "delta_auc": d_obs, "ci_low": lo, "ci_high": hi,
                    "bootstrap_share_le_0": p_le0, "perm_p_shuffle_eeg": p_inc})
        print(f"    {fs:12s} EEG only AUC {obs:.3f} | EEG score+MMSE vs MMSE "
              f"ΔAUC {d_obs:+.3f} [{lo:+.2f}, {hi:+.2f}] p={p_inc:.3f}", flush=True)
        if fs == "spectral":                     # non-linear sensitivity check
            P_rf = repeated_cv(forest(), E, y, n_repeats=20)
            rows.append(row(ds, "AD_vs_FTD", subset, "EEG only (random forest)",
                            y, P_rf, fs=fs))
    return pd.DataFrame(rows), pd.DataFrame(inc), pd.DataFrame(oof)


def nested_lr(df, ds, n_pc=5):
    """Classical check of incremental value: logistic regression
    AD ~ MMSE + age + sex (+ first n_pc principal components of the EEG set),
    likelihood-ratio test of the EEG components."""
    d, y, M, A, S = design(df, "A", "F")
    base = np.hstack([M, A, S])
    m0 = sm.Logit(y, sm.add_constant(base)).fit(disp=0)
    out = []
    for fs, cols in FEATURE_SETS.items():
        Z = StandardScaler().fit_transform(d[cols].to_numpy(float))
        pcs = PCA(n_pc, random_state=RANDOM_SEED).fit(Z)
        m1 = sm.Logit(y, sm.add_constant(np.hstack([base, pcs.transform(Z)]))).fit(disp=0)
        e0 = sm.Logit(y, sm.add_constant(pcs.transform(Z))).fit(disp=0)
        lr = 2 * (m1.llf - m0.llf)
        out.append({"dataset": ds, "features": fs, "n_pc": n_pc,
                    "var_explained": pcs.explained_variance_ratio_.sum(),
                    "lr_stat": lr, "df": n_pc, "p": stats.chi2.sf(lr, n_pc),
                    "pseudo_r2_base": m0.prsquared, "pseudo_r2_full": m1.prsquared,
                    "pseudo_r2_eeg_pcs_only": e0.prsquared})
    return pd.DataFrame(out)


def matched_subset(df, ds, n_perm=N_PERMUTATIONS):
    lo, hi = MATCH_MMSE_RANGE
    d = df[df.Group.isin(["A", "F"]) & df.MMSE.between(lo, hi)].reset_index(drop=True)
    d, y, M, A, S = design(d, "A", "F")
    tag = f"MMSE {lo}-{hi}"
    rows = [row(ds, "AD_vs_FTD", tag, "MMSE raw score (no fitting)", y, -M[:, 0][None, :])]
    for fs, cols in FEATURE_SETS.items():
        E = d[cols].to_numpy(float)
        P = repeated_cv(model(), E, y)
        rows.append(row(ds, "AD_vs_FTD", tag, "EEG only", y, P,
                        perm_test(model(), E, y, auc_rows(y, P).mean(), n=n_perm), fs))
    mw = stats.mannwhitneyu(d.loc[y == 1, "MMSE"], d.loc[y == 0, "MMSE"])
    info = {"n_AD": int(y.sum()), "n_FTD": int((1 - y).sum()),
            "mmse_AD_mean": d.loc[y == 1, "MMSE"].mean(),
            "mmse_FTD_mean": d.loc[y == 0, "MMSE"].mean(), "mmse_mwu_p": mw.pvalue,
            "age_AD_mean": d.loc[y == 1, "Age"].mean(),
            "age_FTD_mean": d.loc[y == 0, "Age"].mean()}
    print(f"    matched: " + ", ".join(f"{r['features']} {r['auc']:.3f}" for r in rows[1:]))
    return pd.DataFrame(rows), info


def vs_controls(df, ds, n_perm=200):
    """Positive control: the same features separate each patient group from controls."""
    rows = []
    for pos, tag in [("A", "AD_vs_CN"), ("F", "FTD_vs_CN")]:
        d, y, M, A, S = design(df, pos, "C")
        rows.append(row(ds, tag, "all", "Age + sex only", y,
                        repeated_cv(model(), np.hstack([A, S]), y)))
        for fs, cols in FEATURE_SETS.items():
            E = d[cols].to_numpy(float)
            P = repeated_cv(model(), E, y)
            rows.append(row(ds, tag, "all", "EEG only", y, P,
                            perm_test(model(), E, y, auc_rows(y, P).mean(), n=n_perm), fs))
    return pd.DataFrame(rows)


def severity_checks(df, oof, ds):
    """(a) Can EEG predict MMSE in patients? (b) Does the EEG-only AD-vs-FTD
    score track MMSE inside each diagnosis?"""
    d = df[df.Group.isin(["A", "F"])].reset_index(drop=True)
    yv = d.MMSE.to_numpy(float)
    out = {"dataset": ds}
    for fs in ["spectral", "all"]:
        X = d[FEATURE_SETS[fs]].to_numpy(float)
        est = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13)))
        r2s, rs = [], []
        for r in range(N_REPEATS):
            pred = cross_val_predict(est, X, yv, cv=KFold(5, shuffle=True, random_state=r))
            r2s.append(1 - ((yv - pred) ** 2).sum() / ((yv - yv.mean()) ** 2).sum())
            rs.append(stats.pearsonr(yv, pred)[0])
        out[f"eeg_{fs}_to_mmse_cv_r2"] = float(np.mean(r2s))
        out[f"eeg_{fs}_to_mmse_cv_r"] = float(np.mean(rs))
    m = oof.merge(d[["participant_id"]], on="participant_id")
    for g in ["A", "F"]:
        s = m[m.Group == g]
        rho, p = stats.spearmanr(s["EEG only (spectral)"], s["MMSE"])
        out[f"within_{g}_rho_probAD_vs_MMSE"], out[f"within_{g}_p"] = float(rho), float(p)
    return out


def univariate(df, ds):
    """AD vs FTD effect per feature, unadjusted and adjusted for MMSE, age, sex."""
    d = df[df.Group.isin(["A", "F"])].copy()
    d["is_AD"] = (d.Group == "A").astype(int)
    d["male"] = (d.Gender == "M").astype(int)
    rows = []
    for fs, cols in FEATURE_SETS.items():
        if fs == "all":
            continue
        for f in cols:
            z = d.copy()
            z["y"] = (z[f] - z[f].mean()) / z[f].std()
            m0 = smf.ols("y ~ is_AD", z).fit()
            m1 = smf.ols("y ~ is_AD + MMSE + Age + male", z).fit()
            rows.append({"dataset": ds, "set": fs, "feature": f,
                         "beta_unadj": m0.params["is_AD"], "p_unadj": m0.pvalues["is_AD"],
                         "beta_adj": m1.params["is_AD"], "p_adj": m1.pvalues["is_AD"],
                         "beta_mmse_adj": m1.params["MMSE"], "p_mmse_adj": m1.pvalues["MMSE"]})
    u = pd.DataFrame(rows)
    for c in ["unadj", "adj", "mmse_adj"]:
        u[f"q_{c}"] = multipletests(u[f"p_{c}"], method="fdr_bh")[1]
    top = u.nsmallest(6, "p_unadj")
    att = float(1 - (top.beta_adj.abs() / top.beta_unadj.abs()).mean())
    print(f"    univariate: {int((u.q_unadj < .05).sum())} FDR-sig unadjusted, "
          f"{int((u.q_adj < .05).sum())} adjusted; top-6 shrink {att:.0%}")
    return u, att


def subgroups(df, ds, long_ids, n_perm=N_PERMUTATIONS):
    """Exploratory: is the AD-vs-FTD EEG pattern the same across patients?

    Patients are split by their photic session (ds006036): complete session
    vs photic block only (an undocumented protocol difference). A model is
    trained on one subgroup and tested on the other (no cross-validation, so
    no small-sample CV bias). Within-subgroup CV AUCs are also reported."""
    d0 = df.copy()
    d0["complete"] = d0.participant_id.isin(long_ids)
    rows, tr = [], []
    for fs, cols in [("spectral", SPECTRAL), ("spectral <13 Hz", SPECTRAL_LOW),
                     ("all", FEATURE_SETS["all"])]:
        parts = {}
        for name, d in [("complete photic session", d0[d0.complete]),
                        ("photic block only", d0[~d0.complete])]:
            dd, y, *_ = design(d, "A", "F")
            E = dd[cols].to_numpy(float)
            P = repeated_cv(model(), E, y)
            rows.append(row(ds, "AD_vs_FTD", f"subgroup: {name}", "EEG only", y, P,
                            perm_test(model(), E, y, auc_rows(y, P).mean(), n=200), fs))
            parts[name] = (E, y)
        for a, b in [("complete photic session", "photic block only"),
                     ("photic block only", "complete photic session")]:
            (Ea, ya), (Eb, yb) = parts[a], parts[b]
            p = model().fit(Ea, ya).predict_proba(Eb)[:, 1][None, :]
            auc = auc_rows(yb, p)[0]
            lo, hi, _ = boot_ci(yb, p)
            rng = np.random.default_rng(RANDOM_SEED)
            null = [auc_rows(yb, model().fit(Ea, rng.permutation(ya))
                             .predict_proba(Eb)[:, 1][None, :])[0] for _ in range(n_perm)]
            tr.append({"dataset": ds, "features": fs, "train": a, "test": b,
                       "n_train": len(ya), "n_test": len(yb), "auc": auc,
                       "ci_low": lo, "ci_high": hi,
                       "perm_p": (1 + sum(v >= auc for v in null)) / (n_perm + 1)})
    tr = pd.DataFrame(tr)
    print("    transfer between subgroups:")
    print(tr[["features", "train", "auc", "ci_low", "ci_high", "perm_p"]].round(3)
          .to_string(index=False))
    return pd.DataFrame(rows), tr


def main():
    summary, all_auc, all_inc, all_lr, all_sub = {}, [], [], [], []
    photic = pd.read_csv(RESULTS / "features_ds006036.csv")
    long_ids = photic.loc[photic.recording_seconds >= LONG_RECORDING_S, "participant_id"]
    for ds in ["ds004504", "ds006036"]:
        df = pd.read_csv(RESULTS / f"features_{ds}.csv")
        excluded = df.loc[df.n_windows < MIN_WINDOWS, "participant_id"].tolist()
        df = df[df.n_windows >= MIN_WINDOWS].reset_index(drop=True)
        print(f"\n=== {ds}: n={len(df)} (excluded {excluded})")

        res, inc, oof = ad_vs_ftd(df, ds)
        lr = nested_lr(df, ds)
        print(lr[["features", "lr_stat", "p"]].round(3).to_string(index=False))
        res_m, match_info = matched_subset(df, ds)
        ctx = vs_controls(df, ds)
        sev = severity_checks(df, oof, ds)
        uni, att = univariate(df, ds)

        # channel-level spectral features (sensitivity, fewer permutations)
        chan = [c for c in df.columns if c.startswith("ch_")]
        d, y, M, A, S = design(df, "A", "F")
        P_c = repeated_cv(model(), d[chan].to_numpy(float), y)
        res_ch = pd.DataFrame([row(ds, "AD_vs_FTD", "all", "EEG only", y, P_c,
                                   perm_test(model(), d[chan].to_numpy(float), y,
                                             auc_rows(y, P_c).mean(), n=200),
                                   "spectral (95 channel-level)")])

        res_sub, sub_diff = subgroups(df, ds, long_ids)
        all_sub.append(sub_diff)
        # same main analysis in the patients with a complete photic session
        long_df = df[df.participant_id.isin(long_ids)]
        res_l, inc_l, _ = ad_vs_ftd(long_df, ds, subset="complete photic session")
        inc = pd.concat([inc, inc_l])
        parts = [res, res_ch, res_m, ctx, res_sub, res_l]

        auc = pd.concat(parts, ignore_index=True)
        auc.to_csv(RESULTS / f"model_auc_{ds}.csv", index=False)
        inc.to_csv(RESULTS / f"incremental_{ds}.csv", index=False)
        lr.to_csv(RESULTS / f"nested_lr_{ds}.csv", index=False)
        oof.to_csv(RESULTS / f"oof_{ds}.csv", index=False)
        uni.to_csv(RESULTS / f"univariate_{ds}.csv", index=False)
        all_auc.append(auc); all_inc.append(inc); all_lr.append(lr)
        summary[ds] = {"n_subjects": len(df), "excluded": excluded,
                       "groups": df.Group.value_counts().to_dict(),
                       "matched": match_info, "severity": sev,
                       "attenuation_top6": att,
                       "n_features_tested": len(uni),
                       "n_fdr_sig_unadj": int((uni.q_unadj < .05).sum()),
                       "n_fdr_sig_adj": int((uni.q_adj < .05).sum())}
        summary[ds]["complete_photic_session"] = long_df.Group.value_counts().to_dict()
    pd.concat(all_auc).to_csv(RESULTS / "model_auc_all.csv", index=False)
    pd.concat(all_inc).to_csv(RESULTS / "incremental_all.csv", index=False)
    pd.concat(all_lr).to_csv(RESULTS / "nested_lr_all.csv", index=False)
    pd.concat(all_sub).to_csv(RESULTS / "subgroup_transfer.csv", index=False)
    with open(RESULTS / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    print("\nSaved results to", RESULTS)


if __name__ == "__main__":
    main()
