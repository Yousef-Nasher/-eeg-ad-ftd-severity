"""Run all person-level checks at once and print a short report."""
from __future__ import annotations

import numpy as np

from .core import (baseline_auc, cv_auc, incremental_value, lr_test, matched_subset,
                   permutation_test)


def audit(X, y, covariate, higher_is_positive=True, adjust=None, n_repeats=50, C=0.1,
          seed=42, n_boot=2000, n_perm=1000, n_jobs=1, verbose=True):
    """Answer four questions about a feature set and a clinical covariate.

    1. How well does the covariate alone separate the classes (no fitting)?
    2. How well do the features alone do (person-wise CV, permutation p)?
    3. Do the features add to the covariate (stacked model; LR test)?
    4. Do the features work in people matched on the covariate?

    X: features, one row per person. y: 0/1. covariate: clinical score.
    higher_is_positive: direction of the covariate, fixed in advance.
    adjust: optional extra covariates (for example age, sex) for the LR test.
    Returns a dict; prints a short report when verbose."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    c = np.asarray(covariate, dtype=float)
    base = baseline_auc(y, c, higher_is_positive, n_boot=n_boot, seed=seed)
    feat = cv_auc(X, y, n_repeats=n_repeats, C=C, seed=seed, n_boot=n_boot)
    feat["perm_p"] = (permutation_test(X, y, feat["auc"], n_perm=n_perm, C=C, seed=seed,
                                       n_jobs=n_jobs) if n_perm else np.nan)
    inc = incremental_value(X, y, c, n_repeats=n_repeats, C=C, seed=seed, n_boot=n_boot,
                            n_perm=n_perm, n_jobs=n_jobs)
    covs = c[:, None] if adjust is None else np.column_stack([c, np.asarray(adjust, float)])
    lrt = lr_test(X, y, covs)
    try:
        mat = matched_subset(X, y, c, n_repeats=n_repeats, C=C, seed=seed, n_boot=n_boot,
                             n_perm=n_perm, n_jobs=n_jobs)
    except ValueError as e:   # no overlap, or too few people in the overlap
        mat = {"error": str(e)}
    out = {"covariate_alone": base,
           "features_alone": {k: v for k, v in feat.items() if k not in ("oof", "per_repeat")},
           "added_value": inc, "lr_test": lrt, "matched": mat}
    if verbose:
        print(report(out))
    return out


def report(res):
    """Plain-text summary of an audit() result."""
    b, f, i, l, m = (res["covariate_alone"], res["features_alone"], res["added_value"],
                     res["lr_test"], res["matched"])
    lines = [
        "Baseline audit",
        f"  Covariate alone (no fitting):  AUC {b['auc']:.2f} ({b['ci_low']:.2f} to {b['ci_high']:.2f})",
        f"  Features alone (person-wise):  AUC {f['auc']:.2f} ({f['ci_low']:.2f} to {f['ci_high']:.2f}), p = {f['perm_p']:.3f}",
        f"  Added to covariate:            dAUC {i['delta_auc']:+.3f} ({i['ci_low']:+.3f} to {i['ci_high']:+.3f}), p = {i['perm_p']:.3f}",
        f"  Likelihood-ratio test:         chi2 {l['lr_stat']:.1f} (df {l['df']}), p = {l['p']:.3f}",
    ]
    if "error" in m:
        lines.append(f"  Matched subset:                not run ({m['error']})")
    else:
        lines.append(f"  Matched on covariate {m['range'][0]:g} to {m['range'][1]:g} "
                     f"({m['n_pos']}/{m['n_neg']}): AUC {m['auc']:.2f} "
                     f"({m['ci_low']:.2f} to {m['ci_high']:.2f}), p = {m['perm_p']:.3f}")
    return "\n".join(lines)
