"""Make the paper figures and tables from the files in results/.

Outputs: figures/fig1..fig4 (.png at 600 dpi and .pdf), figures/figS1,
results/table1_participants.csv, results/table2_incremental.csv
Usage:   python code/06_figures.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIGURES, LONG_RECORDING_S, MATCH_MMSE_RANGE, MIN_WINDOWS, RESULTS

FIGURES.mkdir(exist_ok=True)
# Okabe-Ito colours (colour-blind safe)
C = {"AD": "#D55E00", "FTD": "#0072B2", "CN": "#009E73", "grey": "#7F7F7F",
     "black": "#000000", "leaky": "#E69F00", "subject": "#56B4E9"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10, "axes.titleweight": "bold"})
DS_LABEL = {"ds004504": "Eyes-closed rest (ds004504)",
            "ds006036": "Photic session, stimulation-free data (ds006036)"}


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=600, bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def fig1_mmse():
    d = pd.read_csv(RESULTS / "features_ds004504.csv")
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    rng = np.random.default_rng(1)
    lo, hi = MATCH_MMSE_RANGE
    ax.axhspan(lo - 0.5, hi + 0.5, color="#EEEEEE", zorder=0)
    ax.text(2.45, (lo + hi) / 2, f"overlap\n{lo}-{hi}", va="center", ha="left",
            fontsize=8, color="#555555")
    for i, (g, lab) in enumerate([("A", "AD"), ("F", "FTD"), ("C", "CN")]):
        v = d.loc[d.Group == g, "MMSE"].to_numpy()
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=16, color=C[lab],
                   alpha=0.8, edgecolor="white", linewidth=0.4, zorder=3)
        ax.plot([i - 0.28, i + 0.28], [np.mean(v)] * 2, color="black", lw=1.5, zorder=4)
    ax.set_xticks([0, 1, 2], [f"AD\n(n={sum(d.Group == 'A')})",
                              f"FTD\n(n={sum(d.Group == 'F')})",
                              f"CN\n(n={sum(d.Group == 'C')})"])
    ax.set_xlim(-0.5, 3.2)
    ax.set_ylabel("MMSE score")
    ax.set_ylim(0, 31)
    a = pd.read_csv(RESULTS / "model_auc_ds004504.csv")
    r = a[(a.model == "MMSE raw score (no fitting)") & (a.subset == "all")].iloc[0]
    ax.set_title(f"MMSE alone separates AD from FTD\nAUC {r.auc:.2f} "
                 f"(95% CI {r.ci_low:.2f}-{r.ci_high:.2f})", loc="left")
    save(fig, "fig1_mmse")


def forest(ax, rows, title):
    y = np.arange(len(rows))[::-1]
    for yi, (_, r) in zip(y, rows.iterrows()):
        col = r["colour"]
        ax.plot([r.ci_low, r.ci_high], [yi, yi], color=col, lw=1.6)
        ax.plot(r.auc, yi, "o", color=col, ms=5)
        ax.text(1.02, yi, f"{r.auc:.2f} ({r.ci_low:.2f}-{r.ci_high:.2f})",
                va="center", fontsize=7.5, transform=ax.get_yaxis_transform())
    ax.axvline(0.5, color=C["grey"], ls="--", lw=0.8)
    ax.set_yticks(y, rows["label"])
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("AUC (95% CI)")
    ax.set_title(title, loc="left")


def fig2_auc():
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4), sharey=False)
    for ax, ds in zip(axes, ["ds004504", "ds006036"]):
        a = pd.read_csv(RESULTS / f"model_auc_{ds}.csv")
        a = a[a.subset.isin(["all", f"MMSE {MATCH_MMSE_RANGE[0]}-{MATCH_MMSE_RANGE[1]}"])]
        pick = [
            ("AD_vs_FTD", "all", "", "MMSE raw score (no fitting)", "AD vs FTD: MMSE alone", C["black"]),
            ("AD_vs_FTD", "all", "", "Age + sex only", "AD vs FTD: age + sex", C["grey"]),
            ("AD_vs_FTD", "all", "spectral", "EEG only", "AD vs FTD: EEG spectral", C["FTD"]),
            ("AD_vs_FTD", "all", "connectivity", "EEG only", "AD vs FTD: EEG connectivity", C["FTD"]),
            ("AD_vs_FTD", "all", "complexity", "EEG only", "AD vs FTD: EEG complexity", C["FTD"]),
            ("AD_vs_FTD", "all", "all", "EEG only", "AD vs FTD: EEG all features", C["FTD"]),
            ("AD_vs_FTD", "all", "spectral", "EEG score + MMSE", "AD vs FTD: EEG score + MMSE", C["black"]),
            ("AD_vs_FTD", "MMSE", "spectral", "EEG only", "AD vs FTD, MMSE-matched: EEG", C["FTD"]),
            ("AD_vs_CN", "all", "spectral", "EEG only", "AD vs CN: EEG spectral", C["AD"]),
            ("FTD_vs_CN", "all", "spectral", "EEG only", "FTD vs CN: EEG spectral", C["CN"]),
        ]
        rows = []
        for task, sub, fs, model, label, col in pick:
            m = a[(a.task == task) & a.subset.str.startswith(sub) & (a.model == model)]
            m = m[m.features.fillna("") == fs] if fs else m
            r = m.iloc[0].to_dict()
            r.update(label=label, colour=col)
            rows.append(r)
        forest(ax, pd.DataFrame(rows), DS_LABEL[ds])
        if ds == "ds006036":
            ax.set_yticklabels([])
    fig.tight_layout(w_pad=6)
    save(fig, "fig2_auc")


def fig3_subgroups():
    a = pd.read_csv(RESULTS / "model_auc_all.csv")
    t = pd.read_csv(RESULTS / "subgroup_transfer.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.0))
    for ax, ds in zip(axes, ["ds004504", "ds006036"]):
        rows = []
        for sub, lab in [("complete photic session", "CV within complete-session patients"),
                         ("photic block only", "CV within block-only patients")]:
            m = a[(a.dataset == ds) & (a.subset == f"subgroup: {sub}") &
                  (a.features == "spectral")].iloc[0].to_dict()
            m.update(label=lab, colour=C["FTD"]); rows.append(m)
        for tr, lab in [("complete photic session", "Train complete -> test block-only"),
                        ("photic block only", "Train block-only -> test complete")]:
            m = t[(t.dataset == ds) & (t.features == "spectral") & (t.train == tr)].iloc[0].to_dict()
            m.update(label=lab, colour=C["AD"]); rows.append(m)
        forest(ax, pd.DataFrame(rows), DS_LABEL[ds])
        if ds == "ds006036":
            ax.set_yticklabels([])
    fig.tight_layout(w_pad=6)
    save(fig, "fig3_subgroups")


def _bars(ax, groups, leaky, clean, leaky_err, clean_err, labels):
    """Two bars per group: leaky (orange, hatched) and clean (blue)."""
    x = np.arange(len(groups))
    for k, (v, e, col, hatch, lab) in enumerate([
            (leaky, leaky_err, C["leaky"], "///", labels[0]),
            (clean, clean_err, C["subject"], None, labels[1])]):
        ax.bar(x + (k - 0.5) * 0.38, v, 0.36, yerr=e, color=col, hatch=hatch,
               edgecolor="#444444", linewidth=0.6, label=lab, capsize=2,
               error_kw={"lw": 0.8})
    ax.axhline(0.5, color=C["grey"], ls="--", lw=0.8)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])


def fig4_leakage():
    """(a) splitting EEG segments instead of people; (b) choosing features on
    all patients before cross-validation. Both AD vs FTD in ds004504."""
    L = pd.read_csv(RESULTS / "leakage_ds004504.csv")
    S = pd.read_csv(RESULTS / "selection_leakage.csv")
    N = pd.read_csv(RESULTS / "selection_leakage_null.csv")
    Z = pd.read_csv(RESULTS / "selection_leakage_noise.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1),
                             gridspec_kw={"width_ratios": [2, 4]})

    # (a) segment splitting
    s = L[L.task == "AD_vs_FTD"]
    models = ["random forest", "logistic regression"]
    get = lambda m, sp, c: s[(s.model == m) & (s.split == sp)][c].item()
    _bars(axes[0], ["Random\nforest", "Logistic\nregression"],
          [get(m, "leaky (epoch-wise)", "person_auc") for m in models],
          [get(m, "subject-wise", "person_auc") for m in models],
          [get(m, "leaky (epoch-wise)", "person_auc_sd") for m in models],
          [get(m, "subject-wise", "person_auc_sd") for m in models],
          ["Segments split", "People split"])
    axes[0].set_ylabel("Person-level AUC, AD vs FTD")
    axes[0].set_title("Splitting segments", loc="left")
    axes[0].legend(frameon=False, loc="upper right", fontsize=8)

    # (b) feature selection: real features (k = 10), shuffled labels, pure noise
    lo, hi = MATCH_MMSE_RANGE
    r = S[S.k == 10]
    pick = lambda sc, sub: r[(r.scheme == sc) & (r.subset == sub)].iloc[0]
    A, B = "selection on all patients", "selection inside training folds"
    vals, errs = {A: [], B: []}, {A: [], B: []}
    for sc in (A, B):
        for sub in ["all patients", f"MMSE {lo}-{hi}"]:
            p = pick(sc, sub)
            vals[sc].append(p.auc)
            errs[sc].append([p.auc - p.ci_low, p.ci_high - p.auc])
        for D in (N, Z):
            v = D.loc[D.scheme == sc, "auc"]
            q5, q95 = v.quantile([0.05, 0.95])
            vals[sc].append(v.mean())
            errs[sc].append([v.mean() - q5, q95 - v.mean()])
    _bars(axes[1], ["EEG,\nall patients", f"EEG,\nMMSE {lo}-{hi}",
                    "EEG,\nshuffled labels", "Pure noise,\n213 of 3,610"],
          vals[A], vals[B], np.array(errs[A]).T, np.array(errs[B]).T,
          ["Features chosen on all patients", "Features chosen in training folds"])
    axes[1].set_title("Choosing features before splitting", loc="left")
    axes[1].legend(frameon=False, loc="upper left", fontsize=8)
    axes[1].set_yticklabels([])
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig4_leakage")


def figS1_univariate():
    u = pd.read_csv(RESULTS / "univariate_ds004504.csv")
    fig, ax = plt.subplots(figsize=(4.0, 4.0))
    col = u.set.map({"spectral": C["FTD"], "connectivity": C["CN"], "complexity": C["AD"]})
    ax.scatter(u.beta_unadj, u.beta_adj, s=14, c=col, alpha=0.8)
    lim = max(u.beta_unadj.abs().max(), u.beta_adj.abs().max()) * 1.1
    ax.plot([-lim, lim], [-lim, lim], color=C["grey"], lw=0.8, ls="--")
    ax.axhline(0, color="#CCCCCC", lw=0.6); ax.axvline(0, color="#CCCCCC", lw=0.6)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("AD - FTD difference (SD), unadjusted")
    ax.set_ylabel("AD - FTD difference (SD), adjusted\nfor MMSE, age and sex")
    for s, c in [("spectral", C["FTD"]), ("connectivity", C["CN"]), ("complexity", C["AD"])]:
        ax.scatter([], [], c=c, s=14, label=s)
    ax.legend(frameon=False, fontsize=8)
    save(fig, "figS1_univariate")


def table1():
    d4 = pd.read_csv(RESULTS / "features_ds004504.csv")
    d6 = pd.read_csv(RESULTS / "features_ds006036.csv")
    complete = d6.set_index("participant_id").recording_seconds >= LONG_RECORDING_S
    rows = []
    for g, lab in [("A", "AD"), ("F", "FTD"), ("C", "CN")]:
        a = d4[d4.Group == g]
        b = d6[(d6.Group == g)]
        rows.append({
            "Group": lab, "n": len(a),
            "Female, n (%)": f"{(a.Gender == 'F').sum()} ({100 * (a.Gender == 'F').mean():.0f})",
            "Age, mean (SD)": f"{a.Age.mean():.1f} ({a.Age.std():.1f})",
            "MMSE, mean (SD)": f"{a.MMSE.mean():.1f} ({a.MMSE.std():.1f})",
            "MMSE, range": f"{a.MMSE.min()}-{a.MMSE.max()}",
            "Rest EEG analysed, s, median (IQR)":
                f"{a.clean_seconds.median():.0f} ({a.clean_seconds.quantile(.25):.0f}-{a.clean_seconds.quantile(.75):.0f})",
            "Photic session complete, n": int(complete[a.participant_id].sum()),
            "Photic stimulation-free EEG, s, median (IQR)":
                f"{b.clean_seconds.median():.0f} ({b.clean_seconds.quantile(.25):.0f}-{b.clean_seconds.quantile(.75):.0f})",
            "Photic recordings excluded (<10 windows)": int((b.n_windows < MIN_WINDOWS).sum()),
        })
    t = pd.DataFrame(rows)
    t.to_csv(RESULTS / "table1_participants.csv", index=False)
    print(t.T.to_string())


def table2():
    inc = pd.read_csv(RESULTS / "incremental_all.csv")
    lr = pd.read_csv(RESULTS / "nested_lr_all.csv")
    a = pd.read_csv(RESULTS / "model_auc_all.csv")
    rows = []
    for ds in ["ds004504", "ds006036"]:
        for fs in ["spectral", "connectivity", "complexity", "all"]:
            e = a[(a.dataset == ds) & (a.subset == "all") & (a.features == fs) & (a.model == "EEG only")].iloc[0]
            i = inc[(inc.dataset == ds) & (inc.subset == "all") & (inc.features == fs)].iloc[0]
            l = lr[(lr.dataset == ds) & (lr.features == fs)].iloc[0]
            m = a[(a.dataset == ds) & a.subset.str.startswith("MMSE") & (a.features == fs)].iloc[0]
            rows.append({
                "Recording": ds, "EEG features": fs,
                "EEG alone AUC (95% CI)": f"{e.auc:.2f} ({e.ci_low:.2f}-{e.ci_high:.2f})",
                "EEG alone p": f"{e.perm_p:.3f}",
                "Gain over MMSE, dAUC (95% CI)": f"{i.delta_auc:+.3f} ({i.ci_low:+.3f} to {i.ci_high:+.3f})",
                "Gain p": f"{i.perm_p_shuffle_eeg:.3f}",
                "LR test chi2 (df 5)": f"{l.lr_stat:.1f}", "LR test p": f"{l.p:.3f}",
                "MMSE-matched EEG AUC (95% CI)": f"{m.auc:.2f} ({m.ci_low:.2f}-{m.ci_high:.2f})",
                "MMSE-matched p": f"{m.perm_p:.3f}"})
    t = pd.DataFrame(rows)
    t.to_csv(RESULTS / "table2_incremental.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    fig1_mmse(); fig2_auc(); fig3_subgroups(); fig4_leakage(); figS1_univariate()
    table1(); table2()
    print("Figures saved to", FIGURES)
