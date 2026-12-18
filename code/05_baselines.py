"""Two reference points for reading AD-vs-FTD results on this dataset.

1. How accurate is MMSE alone? Cross-validated accuracy and balanced accuracy
   of a one-variable logistic regression (5-fold CV, 50 repeats), so it can
   be compared with the accuracies reported in published EEG studies.
2. What AUC could these sample sizes detect? Smallest true AUC that a test against chance (AUC = 0.5) would detect with
80% power at a one-sided alpha of 0.05, using the Hanley-McNeil (1982)
standard error. This is an approximation for a single pre-specified score;
cross-validated models need somewhat larger effects.

Outputs: results/mmse_accuracy.csv, results/power.csv
Usage:   python code/05_baselines.py
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from config import MIN_WINDOWS, N_REPEATS, RANDOM_SEED, RESULTS


def mmse_accuracy():
    rows = []
    for ds in ["ds004504", "ds006036"]:
        d = pd.read_csv(RESULTS / f"features_{ds}.csv")
        d = d[(d.n_windows >= MIN_WINDOWS) & d.Group.isin(["A", "F"])]
        y = (d.Group == "A").astype(int).to_numpy()
        X = d[["MMSE"]].to_numpy(float)
        acc, bacc = [], []
        for r in range(N_REPEATS):
            cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_SEED + r)
            p = cross_val_predict(LogisticRegression(), X, y, cv=cv)
            acc.append(accuracy_score(y, p)); bacc.append(balanced_accuracy_score(y, p))
        rows.append({"dataset": ds, "n_AD": int(y.sum()), "n_FTD": int((1 - y).sum()),
                     "accuracy": np.mean(acc), "accuracy_sd": np.std(acc),
                     "balanced_accuracy": np.mean(bacc),
                     "balanced_accuracy_sd": np.std(bacc),
                     "majority_class_accuracy": max(y.mean(), 1 - y.mean())})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "mmse_accuracy.csv", index=False)
    print(out.round(3).to_string(index=False))


def hanley_mcneil_se(auc, n1, n0):
    q1 = auc / (2 - auc)
    q2 = 2 * auc ** 2 / (1 + auc)
    var = (auc * (1 - auc) + (n1 - 1) * (q1 - auc ** 2) + (n0 - 1) * (q2 - auc ** 2)) / (n1 * n0)
    return np.sqrt(var)


def min_detectable_auc(n1, n0, alpha=0.05, power=0.80):
    z_a, z_b = stats.norm.ppf(1 - alpha), stats.norm.ppf(power)
    se0 = hanley_mcneil_se(0.5, n1, n0)
    for auc in np.arange(0.5, 1.0, 0.001):
        if (auc - 0.5) >= z_a * se0 + z_b * hanley_mcneil_se(auc, n1, n0):
            return round(float(auc), 3)
    return np.nan


def main():
    mmse_accuracy()
    rows = []
    for label, n1, n0 in [("AD vs FTD, all (ds004504)", 36, 23),
                          ("AD vs FTD, MMSE 18-23", 23, 14),
                          ("AD vs FTD, complete photic session", 24, 13),
                          ("AD vs FTD, photic block only", 12, 10)]:
        rows.append({"comparison": label, "n_AD": n1, "n_FTD": n0,
                     "min_detectable_auc": min_detectable_auc(n1, n0)})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "power.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
