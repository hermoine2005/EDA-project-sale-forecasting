"""
modules/data_loader.py
Finds the dataset and returns it. This is the "CSV mode" entry point that
lets every machine-learning practical run WITHOUT PostgreSQL.

Order of preference:
    1. dataset/superstore.csv        (your real file - recommended)
    2. any other dataset/*superstore*.csv   (e.g. "Sample - Superstore.csv")
    3. dataset/synthetic_sample.csv  (made-up test data, created automatically)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from modules.utils import DATASET_DIR, SAMPLE_CSV
from modules.data_wrangling import clean_data


def find_real_dataset():
    """Return the path of the real Superstore CSV, or None if it is not there."""
    preferred = DATASET_DIR / "superstore.csv"
    if preferred.exists():
        return preferred
    for p in sorted(DATASET_DIR.glob("*uperstore*.csv")):
        return p
    return None


def read_csv_flexible(path) -> pd.DataFrame:
    """The public Superstore file is often saved as Windows-1252, not UTF-8."""
    last_error = None
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError as e:
            last_error = e
    raise last_error


def load_raw_data():
    """
    Returns (dataframe, source_label, is_sample).
    is_sample is True when the made-up test data is being used.
    """
    real = find_real_dataset()
    if real is not None:
        return read_csv_flexible(real), real.name, False

    if not SAMPLE_CSV.exists():
        from modules.sample_data import generate_sample_csv
        generate_sample_csv(SAMPLE_CSV)
    return read_csv_flexible(SAMPLE_CSV), SAMPLE_CSV.name + " (synthetic)", True


def load_clean_data():
    """Returns (clean_dataframe, cleaning_report, source_label, is_sample)."""
    raw, source, is_sample = load_raw_data()
    clean, report = clean_data(raw)
    return clean, report, source, is_sample
