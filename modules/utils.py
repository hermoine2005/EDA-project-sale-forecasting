"""
modules/utils.py
Shared helpers used by every practical: folder paths, metrics, the
High Sales / Low Sales target, and the feature matrix builder.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CHART_DIR = OUTPUT_DIR / "charts"
SAMPLE_CSV = DATASET_DIR / "synthetic_sample.csv"   # generated test data
CLEANED_CSV = OUTPUT_DIR / "cleaned_data.csv"
SQL_DIR = PROJECT_ROOT / "database"


def ensure_output_dirs():
    """Create outputs/ and outputs/charts/ if they do not exist."""
    CHART_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------- modelling constants
# Sales (outliers capped at the 1st-99th percentile) is the regression target.
REG_TARGET = "Sales_Capped"
# Features known BEFORE a sale is finished. We deliberately do NOT use
# Profit to predict Sales (that would be "data leakage").
MODEL_NUMERIC_FEATURES = ["Quantity", "Discount", "Order Month"]
MODEL_CATEGORY_FEATURES = ["Category", "Region", "Segment", "Ship Mode"]


def regression_metrics(y_true, y_pred) -> dict:
    """MAE, MSE, RMSE and R2 for a regression model."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def add_sales_class(df: pd.DataFrame, threshold=None):
    """
    Add the classification target used by Logistic Regression and the
    Decision Tree:  High Sales (1) if Sales > threshold, else Low Sales (0).
    The default threshold is the MEDIAN sales value, which gives two
    roughly equal-sized classes.
    Returns (new_dataframe, threshold_used).
    """
    out = df.copy()
    if threshold is None:
        threshold = float(out["Sales"].median())
    out["High_Sales"] = (out["Sales"] > threshold).astype(int)
    out["Sales_Class"] = np.where(out["High_Sales"] == 1, "High Sales", "Low Sales")
    return out, float(threshold)


def build_feature_matrix(df: pd.DataFrame, numeric_cols=None, category_cols=None) -> pd.DataFrame:
    """
    Turn the chosen columns into a purely numeric table for scikit-learn.
    Text columns are converted with one-hot encoding (get_dummies).
    """
    numeric_cols = list(numeric_cols) if numeric_cols is not None else MODEL_NUMERIC_FEATURES
    category_cols = list(category_cols) if category_cols is not None else MODEL_CATEGORY_FEATURES
    parts = [df[numeric_cols].astype(float)] if numeric_cols else []
    if category_cols:
        parts.append(pd.get_dummies(df[category_cols].astype(str), drop_first=True, dtype=float))
    if not parts:
        raise ValueError("Select at least one feature.")
    return pd.concat(parts, axis=1)
