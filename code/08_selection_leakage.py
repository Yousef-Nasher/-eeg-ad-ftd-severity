"""How much does choosing features on the whole cohort inflate AD-vs-FTD accuracy?

Some studies on ds004504 choose their EEG features once, on all participants,
and only then run cross-validation. The test participants have then already
helped to pick the features, even when every split is by person.

Here the same pool of person-level features (84 regional + 95 channel-level
features, 179 in all) is used two ways, with the same model as the main
analysis (L2 logistic regression, C = 0.1):
  - selection on all patients: the k features with the largest ANOVA F
    between AD and FTD are chosen once, on all 59 patients, then 5-fold CV
  - selection inside training folds: the same rule, refit in every training fold
k = 10 is the main setting; k = 5 and 20 are sensitivity checks.
Each scheme is run with 5-fold CV repeated 50 times. The AUC is reported for
all patients and, from the same out-of-fold predictions without refitting,
for the patients with MMSE 18-23.
A label-permutation null (200 shuffles, one 5-fold split each) shows what each
scheme gives when the labels carry no information at all.
Finally, the same two schemes are run on pure noise at a larger scale: 3,610
random candidate features for the same 59 patients, 213 of them chosen
(100 simulated data sets).

Outputs: results/selection_leakage.csv, results/selection_leakage_null.csv,
         results/selection_leakage_noise.csv
Usage:   python code/08_selection_leakage.py
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import (BANDS, MATCH_MMSE_RANGE, N_BOOT, N_REPEATS, RANDOM_SEED,
                    REGIONS, RESULTS)

SPECTRAL = ([f"relpow_{b}_{r}" for r in REGIONS for b in BANDS]
            + ["log_theta_alpha", "log_slowing_ratio",
               "posterior_peak_freq", "posterior_centroid_freq"]
            + [f"aperiodic_exponent_{r}" for r in REGIONS])
CONNECTIVITY = [f"wpli_{b}_{r}" for b in BANDS for r in ["global", *REGIONS]]
COMPLEXITY = [f"{m}_{r}" for m in ["spec_entropy", "perm_entropy",
                                   "hjorth_mobility", "hjorth_complexity"]
              for r in REGIONS]
K_VALUES = [10, 5, 20]          # 10 is the main setting
N_NULL = 200


def logit():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))


def auc_rows(y, P):
    P = np.atleast_2d(P)
    r = stats.rankdata(P, axis=1)
    n1 = int(y.sum()); n0 = len(y) - n1
    return (r[:, y == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot_ci(y, P, n=N_BOOT, seed=RANDOM_SEED):
    """Subject bootstrap of the mean per-repeat AUC (as in 03_analysis.py)."""
    rng = np.random.default_rng(seed)
    vals = []
    while len(vals) < n:
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        vals.append(auc_rows(y[i], P[:, i]).mean())
    return tuple(np.percentile(vals, [2.5, 97.5]))


def oof(X, y, k, scheme, seed):
    """Out-of-fold P(AD) for one 5-fold split."""
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    if scheme == "selection on all patients":
        keep = SelectKBest(f_classif, k=k).fit(X, y).get_support()
        return cross_val_predict(logit(), X[:, keep], y, cv=cv, method="predict_proba")[:, 1]
    est = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=k),
                        LogisticRegression(C=0.1, max_iter=5000))
    return cross_val_predict(clone(est), X, y, cv=cv, method="predict_proba")[:, 1]


def main():
    df = pd.read_csv(RESULTS / "features_ds004504.csv")
    d = df[df.Group.isin(["A", "F"])].reset_index(drop=True)
    pool = SPECTRAL + CONNECTIVITY + COMPLEXITY + [c for c in d.columns if c.startswith("ch_")]
    X = d[pool].to_numpy(float)
    y = (d.Group == "A").astype(int).to_numpy()
    lo, hi = MATCH_MMSE_RANGE
    m = d.MMSE.between(lo, hi).to_numpy()
    print(f"AD n={y.sum()}, FTD n={(1 - y).sum()}, candidate features={X.shape[1]}, "
          f"MMSE {lo}-{hi}: AD n={y[m].sum()}, FTD n={(1 - y[m]).sum()}")

    rows = []
    for k in K_VALUES:
        for scheme in ["selection on all patients", "selection inside training folds"]:
            P = np.vstack([oof(X, y, k, scheme, RANDOM_SEED + r) for r in range(N_REPEATS)])
            for subset, idx in [("all patients", np.ones(len(y), bool)),
                                (f"MMSE {lo}-{hi}", m)]:
                a = auc_rows(y[idx], P[:, idx])
                cl, ch = boot_ci(y[idx], P[:, idx])
                rows.append({"k": k, "scheme": scheme, "subset": subset,
                             "n_AD": int(y[idx].sum()), "n_FTD": int((1 - y[idx]).sum()),
                             "auc": a.mean(), "auc_sd_repeats": a.std(),
                             "ci_low": cl, "ci_high": ch})
                print(f"  k={k:2d} {scheme:32s} {subset:13s} AUC {a.mean():.3f} "
                      f"[{cl:.2f}, {ch:.2f}]", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "selection_leakage.csv", index=False)

    # label-permutation null for the main setting (k = 10)
    rng = np.random.default_rng(RANDOM_SEED)
    null = []
    for i in range(N_NULL):
        yp = rng.permutation(y)
        for scheme in ["selection on all patients", "selection inside training folds"]:
            p = oof(X, yp, 10, scheme, i)
            null.append({"perm": i, "scheme": scheme, "auc": auc_rows(yp, p)[0],
                         "auc_mmse_subset": auc_rows(yp[m], p[m])[0]})
    null = pd.DataFrame(null)
    null.to_csv(RESULTS / "selection_leakage_null.csv", index=False)
    print(null.groupby("scheme")[["auc", "auc_mmse_subset"]]
          .describe(percentiles=[.05, .5, .95]).round(3).T.to_string())
    obs = pd.DataFrame(rows).query("k == 10")
    for scheme in ["selection on all patients", "selection inside training folds"]:
        for subset, col in [("all patients", "auc"), (f"MMSE {lo}-{hi}", "auc_mmse_subset")]:
            o = obs[(obs.scheme == scheme) & (obs.subset == subset)].auc.item()
            nv = null.loc[null.scheme == scheme, col].to_numpy()
            print(f"  permutation p, {scheme}, {subset}: "
                  f"{(1 + (nv >= o).sum()) / (len(nv) + 1):.3f}")

    # pure noise at a larger scale: 3,610 candidates, 213 chosen
    noise = []
    for i in range(100):
        Z = np.random.default_rng(1000 + i).standard_normal((len(y), 3610))
        for scheme in ["selection on all patients", "selection inside training folds"]:
            p = oof(Z, y, 213, scheme, i)
            noise.append({"sim": i, "scheme": scheme, "auc": auc_rows(y, p)[0],
                          "auc_mmse_subset": auc_rows(y[m], p[m])[0]})
    noise = pd.DataFrame(noise)
    noise.to_csv(RESULTS / "selection_leakage_noise.csv", index=False)
    print(noise.groupby("scheme")[["auc", "auc_mmse_subset"]]
          .describe(percentiles=[.05, .5, .95]).round(3).T.to_string())


if __name__ == "__main__":
    main()
