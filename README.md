# EEG, dementia severity and Alzheimer's disease versus frontotemporal dementia

[![tests](https://github.com/Yousef-Nasher/eeg-ad-ftd-severity/actions/workflows/tests.yml/badge.svg)](https://github.com/Yousef-Nasher/eeg-ad-ftd-severity/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25394484.svg)](https://doi.org/10.5281/zenodo.25394484)

Code for the paper:

> Nasher YM, Alqumbaey M. Does EEG separate Alzheimer's disease from frontotemporal dementia beyond dementia severity? A reanalysis of an open dataset with subject-wise validation. Manuscript submitted for publication.

Archived code and results: Zenodo, doi:[10.5281/zenodo.25394484](https://doi.org/10.5281/zenodo.25394484).

## The question

The AHEPA EEG dataset (OpenNeuro **ds004504**) is the most used open dataset for telling
Alzheimer's disease (AD) from frontotemporal dementia (FTD) with EEG. In this cohort the
AD patients have lower MMSE scores than the FTD patients. We ask:

1. How well does MMSE alone separate AD from FTD?
2. Does EEG separate them when every split is made by person, and does it add anything to MMSE?
3. Is the EEG pattern the same across patients?
4. How much does splitting EEG segments (instead of people) inflate the result?

We use the eyes-closed rest recordings (ds004504) and the photic session of the same
people (**ds006036**, stimulation-free data only).

## Main results

| | AUC (95% CI) |
|---|---|
| MMSE alone, AD vs FTD | 0.81 (0.69-0.91) |
| EEG spectral features, AD vs FTD | 0.55 (0.40-0.69) |
| EEG spectral features, AD vs controls | 0.87 (0.78-0.95) |
| EEG, AD vs FTD, MMSE-matched patients | 0.40 (0.26-0.56) |
| Leaky split (by EEG window), AD vs FTD, random forest | 0.90 |
| Subject-wise split, same features and model | 0.43 |

EEG did not add to MMSE. A pattern found in 37 patients did not transfer to the other 22.
Full numbers are in `results/`.

## What you need

- Windows, macOS or Linux; 8 GB RAM; about 5 GB free disk space. No GPU.
- Python 3.11 or newer (the results were made with Python 3.13).

## How to run

Open a terminal in this folder:

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt

python code/01_download.py    # about 4 GB from OpenNeuro into ./data
python code/02_features.py    # features for every person          (~4 min)
python code/03_analysis.py    # models and permutation tests       (~25 min on 2 CPU cores)
python code/04_leakage.py     # leaky vs subject-wise splitting    (~8 min)
python code/05_baselines.py   # MMSE accuracy and power            (<1 min)
python code/08_selection_leakage.py  # feature selection before vs inside folds (~1 min)
python code/06_figures.py     # figures and tables
```

Optional: the `baselineaudit` package and its worked example on the study data:

```bash
pip install ./packages/python
python code/07_audit_example.py
```

Or run everything at once: `python code/run_all.py`.

For a quick test, use fewer permutations: `NPERM=50 python code/03_analysis.py`
(Windows PowerShell: `$env:NPERM=50; python code/03_analysis.py`). AUCs and confidence
intervals do not depend on the number of permutations; only the p-values do.

The data are not stored in this repository. `01_download.py` fetches the exact versions
used in the paper (ds004504 v1.0.9, ds006036 v1.1.0). Both are CC0.

## What each script does

| Script | What it does | Main outputs |
|---|---|---|
| `config.py` | Paths, dataset versions, bands, regions, number of repeats and permutations | |
| `01_download.py` | Downloads the preprocessed EEG and participant tables | `data/` |
| `02_features.py` | One row per person: spectral (34), connectivity (30, debiased wPLI) and complexity (20) features. In ds006036 all flashes (±1 s), data boundaries (±0.5 s), annotated artefacts (±1 s) and zero padding are masked out. Also saves 60 windows per person for the leakage demo. | `results/features_*.csv`, `results/epochs_*.csv` |
| `03_analysis.py` | AD vs FTD with 5-fold CV repeated 50 times; bootstrap CIs; permutation tests; gain of EEG over MMSE (stacked model and likelihood-ratio test); MMSE-matched subset; per-feature regressions; transfer between patient subgroups; AD and FTD vs controls | `results/model_auc_*.csv`, `incremental_*.csv`, `nested_lr_*.csv`, `subgroup_transfer.csv`, `univariate_*.csv`, `summary.json` |
| `04_leakage.py` | Same features classified with window-wise and person-wise splits | `results/leakage_*.csv` |
| `05_baselines.py` | Cross-validated accuracy of MMSE alone; smallest AUC these sample sizes can detect | `results/mmse_accuracy.csv`, `results/power.csv` |
| `08_selection_leakage.py` | Features chosen on all patients before cross-validation vs inside each training fold, with real labels, shuffled labels and pure noise (213 of 3,610 random features) | `results/selection_leakage*.csv` |
| `06_figures.py` | Paper figures and tables | `figures/`, `results/table*.csv` |
| `07_audit_example.py` / `.R` | The `baselineaudit` package (Python / R) run on the study data | `results/audit_ds004504_*.txt` |

## Design choices

- **One row per person.** Cross-validation is therefore subject-wise.
- **Fit on training folds only.** Scaling and confound regression never see the test fold.
- **Fixed model.** L2 logistic regression with C = 0.1, set before analysis and not tuned.
- **MMSE as reference.** Every EEG result is shown next to MMSE alone.
- **Data notes.** The two participant tables are identical, and MMSE is given for everyone.
  The FTD MMSE SD is 2.64, not 8.22 as printed in the dataset README. In ds006036, 22 patients
  (12 AD, 10 FTD) and no controls have a short session that holds only the photic block.

## Mapping to the paper

| Paper item | File |
|---|---|
| Table 1 | `results/table1_participants.csv` |
| Table 2 | `results/table2_incremental.csv` |
| Figure 1 | `figures/fig1_mmse.png` |
| Figure 2 | `figures/fig2_auc.png` |
| Figure 3 | `figures/fig3_subgroups.png` |
| Figure 4 | `figures/fig4_leakage.png` |
| Supplementary Figure S1 | `figures/figS1_univariate.png` |
| Supplementary Tables | `results/model_auc_all.csv`, `subgroup_transfer.csv`, `univariate_*.csv`, `leakage_*.csv`, `selection_leakage*.csv` |

## The baselineaudit package (Python and R)

`packages/` holds a small package that runs the person-level checks of this study on
any data set with one row per person: the clinical score alone, the features alone,
the gain of the features over the score, a likelihood-ratio test, an analysis in
people matched on the score, and a record-wise versus person-wise comparison.
The Python and R versions have the same functions and give the same results on the
same folds. See [`packages/README.md`](packages/README.md).

## Tests

Every push and pull request runs, on GitHub Actions (`.github/workflows/tests.yml`):

- the Python package tests (Python 3.10 and 3.12), including exact reproduction of the
  paper's numbers;
- `R CMD check` of the R package with its tests, including agreement with Python on
  the same folds;
- a check that both languages use identical test data;
- a compile check of the analysis scripts.

Run them locally:

```bash
pip install "./packages/python[test]" && pytest packages/python/tests
Rscript -e 'testthat::test_local("packages/R/baselineaudit")'
```

## Authors

- Yousef M. Nasher (equal contribution), Faculty of Medicine and Health Sciences, Sana’a University, Sana’a, Yemen. ORCID [0009-0001-3704-3149](https://orcid.org/0009-0001-3704-3149), yousefnasher76@gmail.com
- Marwan Alqumbaey (equal contribution), Faculty of Medicine and Health Sciences, Sana’a University, Sana’a, Yemen. ORCID [0009-0004-8688-9556](https://orcid.org/0009-0004-8688-9556), marwanalqumbaey@gmail.com

## Citation

Please cite the paper (see `CITATION.cff`) and the two datasets:

- Miltiadous A, et al. A dataset of scalp EEG recordings of Alzheimer's disease, frontotemporal
  dementia and healthy subjects from routine EEG. *Data* 2023;8:95. doi:10.3390/data8060095.
  OpenNeuro ds004504, doi:10.18112/openneuro.ds004504.v1.0.9
- Ntetska A, et al. A complementary dataset of scalp EEG recordings ... obtained from
  photostimulation EEG. *Data* 2025;10:64. doi:10.3390/data10050064.
  OpenNeuro ds006036, doi:10.18112/openneuro.ds006036.v1.1.0

## License

Code: MIT (see `LICENSE`). Data: CC0, from OpenNeuro; not redistributed here.
