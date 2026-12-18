"""Shared settings for all scripts."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# OpenNeuro snapshots used in the paper (pinned for reproducibility)
DATASETS = {
    # resting state, eyes closed
    "ds004504": {"version": "1.0.9",
                 "deriv_glob": "derivatives/sub-*/eeg/*_eeg.set", "window_s": 4.0},
    # photic stimulation session of the same 88 people; only the
    # stimulation-free stretches are used (2-s windows: they come in short pieces)
    "ds006036": {"version": "1.1.0",
                 "deriv_glob": "derivatives/eeglab/sub-*/eeg/*_eeg.set", "window_s": 2.0},
}

BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}
TOTAL_RANGE = (1.0, 45.0)

# 10-20 channels grouped into scalp regions
REGIONS = {
    "frontal": ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8"],
    "central": ["C3", "Cz", "C4"],
    "temporal": ["T3", "T4", "T5", "T6"],
    "parietal": ["P3", "Pz", "P4"],
    "occipital": ["O1", "O2"],
}
POSTERIOR = ["P3", "Pz", "P4", "O1", "O2", "T5", "T6"]

MIN_WINDOWS = 10           # subjects with fewer clean windows are excluded
MAX_CONN_EPOCHS = 200      # non-overlapping windows used for wPLI and complexity
EPOCHS_PER_SUBJECT = 60    # non-overlapping windows kept for the leakage demo
APERIODIC_RANGE = (2.0, 40.0)
LONG_RECORDING_S = 150     # ds006036: recordings shorter than this hold only the photic block

RANDOM_SEED = 42
N_REPEATS = 50             # repeats of stratified 5-fold CV
N_PERMUTATIONS = int(os.environ.get("NPERM", 1000))   # NPERM=50 for a quick test
N_BOOT = 2000
MATCH_MMSE_RANGE = (18, 23)  # MMSE range where AD and FTD overlap
