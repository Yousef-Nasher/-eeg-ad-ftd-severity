"""How much does a segment-wise (epoch-wise) split inflate AD-vs-FTD accuracy?

Many published studies on ds004504 cut each recording into short segments and
split the segments, not the people, into training and test sets. Segments
from the same person then sit on both sides of the split, and the model can
recognise the person instead of the disease.

Here the same epoch-level features (log relative band power, 5 bands x 5
regions, 60 non-overlapping windows per person) are classified two ways:
  - leaky:      5-fold CV over epochs (people appear in training and test)
  - subject-wise: 5-fold CV grouped by person (no person in both)
Repeated 10 times with a random forest and with logistic regression.

Outputs: results/leakage_<dataset>.csv
Usage:   python code/04_leakage.py
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import BANDS, MIN_WINDOWS, RANDOM_SEED, REGIONS, RESULTS

FEATS = [f"relpow_{b}_{r}" for r in REGIONS for b in BANDS]
N_REPEATS = 10
MODELS = {
    "random forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=1,
                                            n_jobs=-1, random_state=RANDOM_SEED),
    "logistic regression": make_pipeline(StandardScaler(),
                                         LogisticRegression(C=0.1, max_iter=5000)),
}


def run(ds, pos, neg, task):
    ep = pd.read_csv(RESULTS / f"epochs_{ds}.csv")
    counts = ep.participant_id.value_counts()
    ep = ep[ep.participant_id.isin(counts[counts >= MIN_WINDOWS].index)]
    ep = ep[ep.Group.isin([pos, neg])].reset_index(drop=True)
    y = (ep.Group == pos).astype(int).to_numpy()
    X = ep[FEATS].to_numpy(float)
    g = ep.participant_id.to_numpy()
    rows = []
    for mname, est in MODELS.items():
        for split in ["leaky (epoch-wise)", "subject-wise"]:
            ep_auc, subj_auc = [], []
            for r in range(N_REPEATS):
                if split.startswith("leaky"):
                    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_SEED + r)
                    p = cross_val_predict(clone(est), X, y, cv=cv, method="predict_proba")[:, 1]
                else:
                    cv = StratifiedGroupKFold(5, shuffle=True, random_state=RANDOM_SEED + r)
                    p = cross_val_predict(clone(est), X, y, cv=cv, groups=g,
                                          method="predict_proba")[:, 1]
                ep_auc.append(roc_auc_score(y, p))
                s = pd.DataFrame({"g": g, "y": y, "p": p}).groupby("g").mean()
                subj_auc.append(roc_auc_score(s.y, s.p))
            rows.append({"dataset": ds, "task": task, "model": mname, "split": split,
                         "n_people": len(np.unique(g)), "n_epochs": len(y),
                         "epoch_auc": np.mean(ep_auc), "epoch_auc_sd": np.std(ep_auc),
                         "person_auc": np.mean(subj_auc), "person_auc_sd": np.std(subj_auc)})
            print(f"  {ds} {task:10s} {mname:20s} {split:20s} "
                  f"epoch AUC {np.mean(ep_auc):.3f}  person AUC {np.mean(subj_auc):.3f}",
                  flush=True)
    return rows


def main():
    for ds in ["ds004504", "ds006036"]:
        rows = []
        for pos, neg, task in [("A", "F", "AD_vs_FTD"), ("A", "C", "AD_vs_CN")]:
            rows += run(ds, pos, neg, task)
        pd.DataFrame(rows).to_csv(RESULTS / f"leakage_{ds}.csv", index=False)


if __name__ == "__main__":
    main()
