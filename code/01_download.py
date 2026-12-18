"""Download the two OpenNeuro datasets (preprocessed EEG + participant tables).

Both datasets are public (CC0); no registration is needed. About 4 GB in total.
The snapshot versions are fixed in config.py.

Usage:  python code/01_download.py
"""
import openneuro

from config import DATA, DATASETS

DATA.mkdir(parents=True, exist_ok=True)

openneuro.download(
    dataset="ds004504", tag=DATASETS["ds004504"]["version"],
    target_dir=DATA / "ds004504",
    include=["participants.tsv", "participants.json", "dataset_description.json",
             "README", "CHANGES", "derivatives/*"],
)
openneuro.download(
    dataset="ds006036", tag=DATASETS["ds006036"]["version"],
    target_dir=DATA / "ds006036",
    include=["participants.tsv", "participants.json", "dataset_description.json",
             "README", "CHANGES", "derivatives/*"],
)
print("Done. Data are in", DATA)
