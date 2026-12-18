"""Run the whole analysis in order: download, features, analysis, leakage,
baselines, feature-selection leakage, figures.  Usage:  python code/run_all.py
Set NPERM=50 first for a quick test run (the full run uses 1,000)."""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for script in ["01_download.py", "02_features.py", "03_analysis.py",
               "04_leakage.py", "05_baselines.py", "08_selection_leakage.py",
               "06_figures.py"]:
    print(f"\n######## {script}")
    runpy.run_path(str(HERE / script), run_name="__main__")
