"""
modules/data_wrangling.py  -  PRACTICAL 3: Apply Data Wrangling

Steps: load -> inspect -> fix data types -> remove duplicates -> handle missing
values -> detect/handle outliers -> transform -> aggregate -> export -> visualise.

Run on its own (from the project folder):
    python modules/data_wrangling.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")                      # draw charts without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from modules.utils import CHART_DIR, CLEANED_CSV, ensure_output_dirs

REQUIRED_COLUMNS = [
    "Order ID", "Order Date", "Ship Date", "Ship Mode", "Customer ID", "Customer Name",
    "Segment", "Country", "City", "State", "Region", "Product ID", "Category",
    "Sub-Category", "Product Name", "Sales", "Quantity", "Discount", "Profit",
]
DATE_COLUMNS = ["Order Date", "Ship Date"]
NUMERIC_COLUMNS = ["Sales", "Quantity", "Discount", "Profit"]
KEY_COLUMNS = ["Order ID", "Order Date", "Customer ID", "Product ID", "Product Name"]

sns.set_theme(style="whitegrid")
MAIN_COLOR = "#1f7a8c"
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# ------------------------------------------------------------ inspection
def dataset_info(df: pd.DataFrame) -> pd.DataFrame:
    """Like df.info(), but as a table that Streamlit can display."""
    return pd.DataFrame({
        "Column": df.columns,
        "Data Type": [str(t) for t in df.dtypes],
        "Non-Null Count": df.notna().sum().values,
        "Missing": df.isna().sum().values,
        "Unique Values": df.nunique().values,
    })


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Missing values per column (only columns that have any, or all if none)."""
    out = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": df.isna().sum().values,
        "Missing %": (df.isna().mean().values * 100).round(2),
    })
    return out.sort_values("Missing Values", ascending=False).reset_index(drop=True)


def check_required_columns(df: pd.DataFrame):
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            "The CSV file is missing these required columns: " + ", ".join(missing)
            + ". Please use the Sample Superstore dataset."
        )


def parse_dates(series: pd.Series) -> pd.Series:
    """
    Convert text to dates. Superstore uses month/day/year (11/8/2016 = 8 Nov 2016), but some copies
    use day/month/year or year-month-day, so we try the likely formats and keep the best one.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    text = series.astype("string").str.strip()
    best, best_valid = None, -1
    for fmt in ("%m/%d/%Y", "%d/%m/%Y", "%Y-%m-%d", "%m-%d-%Y", "%d-%m-%Y"):
        parsed = pd.to_datetime(text, format=fmt, errors="coerce")
        valid = int(parsed.notna().sum())
        if valid > best_valid:
            best, best_valid = parsed, valid
    if best_valid < text.notna().sum() * 0.95:           # unusual format: let pandas guess
        best = pd.to_datetime(text, errors="coerce")
    return best


# ------------------------------------------------------------- outliers
def iqr_bounds(series: pd.Series, factor: float = 1.5):
    """Outlier fences using the IQR rule: Q1 - 1.5*IQR  and  Q3 + 1.5*IQR."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - factor * iqr), float(q3 + factor * iqr)


def outlier_report(df: pd.DataFrame, columns=("Sales", "Profit", "Quantity")) -> pd.DataFrame:
    rows = []
    for col in columns:
        low, high = iqr_bounds(df[col])
        n_out = int(((df[col] < low) | (df[col] > high)).sum())
        rows.append({
            "Column": col, "Lower Fence": round(low, 2), "Upper Fence": round(high, 2),
            "Outlier Rows": n_out, "Outlier %": round(100 * n_out / len(df), 2),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------- main cleaning
def clean_data(raw: pd.DataFrame):
    """
    Clean the raw Superstore data.
    Returns (clean_dataframe, report) where report has a step-by-step 'log'
    list and an 'outliers' table.
    """
    check_required_columns(raw)
    log = []
    df = raw.copy()
    df.columns = [c.strip() for c in df.columns]
    log.append(f"Loaded {len(df):,} rows and {df.shape[1]} columns.")

    # 1. Strip stray spaces from text columns
    text_cols = [c for c in df.columns if c not in NUMERIC_COLUMNS + DATE_COLUMNS + ["Row ID"]]
    for c in text_cols:
        df[c] = df[c].astype("string").str.strip()
    log.append("Trimmed leading/trailing spaces in text columns.")

    # 2. Correct data types
    for c in DATE_COLUMNS:
        df[c] = parse_dates(df[c])
    for c in NUMERIC_COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if "Row ID" in df.columns:
        df["Row ID"] = pd.to_numeric(df["Row ID"], errors="coerce")
    log.append("Converted Order Date / Ship Date to datetime and Sales, Quantity, Discount, Profit to numbers.")

    # 3. Remove duplicate records (ignore Row ID, because duplicates get a new Row ID)
    compare_cols = [c for c in df.columns if c != "Row ID"]
    n_dup = int(df.duplicated(subset=compare_cols).sum())
    df = df.drop_duplicates(subset=compare_cols).copy()
    log.append(f"Removed {n_dup} duplicate rows.")

    # 4. Missing values
    n_before = len(df)
    df = df.dropna(subset=KEY_COLUMNS).copy()
    log.append(f"Dropped {n_before - len(df)} rows missing a key field ({', '.join(KEY_COLUMNS)}).")

    for c in ["Sales", "Quantity", "Profit"]:
        n_na = int(df[c].isna().sum())
        if n_na:
            df[c] = df[c].fillna(df[c].median())
        log.append(f"{c}: filled {n_na} missing values with the median.")
    n_na = int(df["Discount"].isna().sum())
    df["Discount"] = df["Discount"].fillna(0.0)
    log.append(f"Discount: filled {n_na} missing values with 0 (no discount recorded).")

    ship_days = (df["Ship Date"] - df["Order Date"]).dt.days
    n_na = int(df["Ship Date"].isna().sum())
    if n_na:
        df["Ship Date"] = df["Ship Date"].fillna(df["Order Date"] + pd.to_timedelta(ship_days.median(), unit="D"))
    log.append(f"Ship Date: filled {n_na} missing values using the median shipping time.")

    other_text = [c for c in text_cols if df[c].isna().any()]
    for c in other_text:
        n_na = int(df[c].isna().sum())
        df[c] = df[c].fillna("Unknown")
        log.append(f"{c}: filled {n_na} missing values with 'Unknown'.")

    df["Quantity"] = df["Quantity"].round().astype(int)

    # 5. Outliers: detect with IQR, handle by capping (winsorising) into NEW columns.
    # The original Sales/Profit are kept so business totals stay correct.
    outliers = outlier_report(df)
    for col in ["Sales", "Profit"]:
        low, high = df[col].quantile(0.01), df[col].quantile(0.99)
        df[f"{col}_Capped"] = df[col].clip(lower=low, upper=high)
    log.append("Outliers detected with the IQR rule. Large orders are real sales, so original Sales/Profit are KEPT; "
               "capped copies (Sales_Capped, Profit_Capped at the 1st-99th percentile) are created for modelling.")

    # 6. Transformation: new useful columns
    df["Order Year"] = df["Order Date"].dt.year.astype(int)
    df["Order Quarter"] = df["Order Date"].dt.quarter.astype(int)
    df["Order Month"] = df["Order Date"].dt.month.astype(int)
    df["Order Month Name"] = df["Order Month"].map(lambda m: MONTH_NAMES[m - 1])
    df["Order YearMonth"] = df["Order Date"].dt.strftime("%Y-%m")
    df["Order Day Name"] = df["Order Date"].dt.day_name()
    df["Shipping Days"] = (df["Ship Date"] - df["Order Date"]).dt.days
    df["Profit Margin"] = np.where(df["Sales"] > 0, df["Profit"] / df["Sales"], 0.0)
    df["Discount Band"] = pd.cut(
        df["Discount"], bins=[-0.001, 0.0, 0.2, 0.5, 1.0],
        labels=["No Discount", "Low (up to 20%)", "Medium (20-50%)", "High (over 50%)"],
    ).astype(str)
    log.append("Created: Order Year/Quarter/Month/Month Name/YearMonth/Day Name, Shipping Days, "
               "Profit Margin, Discount Band.")

    df = df.sort_values(["Order Date", "Order ID"]).reset_index(drop=True)
    log.append(f"Final cleaned dataset: {len(df):,} rows and {df.shape[1]} columns.")
    return df, {"log": log, "outliers": outliers}


# ----------------------------------------------------------- aggregation
def sales_by_category(df):
    return (df.groupby("Category", as_index=False)
              .agg(Total_Sales=("Sales", "sum"), Total_Profit=("Profit", "sum"), Orders=("Order ID", "nunique"))
              .sort_values("Total_Sales", ascending=False))


def profit_by_region(df):
    return (df.groupby("Region", as_index=False)
              .agg(Total_Sales=("Sales", "sum"), Total_Profit=("Profit", "sum"))
              .sort_values("Total_Profit", ascending=False))


def monthly_sales(df):
    return (df.groupby("Order YearMonth", as_index=False)
              .agg(Total_Sales=("Sales", "sum"), Total_Profit=("Profit", "sum"))
              .sort_values("Order YearMonth"))


def top_products(df, n=10):
    return (df.groupby("Product Name", as_index=False)
              .agg(Total_Sales=("Sales", "sum"), Total_Profit=("Profit", "sum"))
              .sort_values("Total_Sales", ascending=False).head(n))


def discount_vs_sales(df):
    return (df.groupby("Discount", as_index=False)
              .agg(Average_Sales=("Sales", "mean"), Total_Sales=("Sales", "sum"), Rows=("Sales", "size")))


# --------------------------------------------------------- visualisation
def plot_sales_by_category(df):
    data = sales_by_category(df)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(data=data, x="Category", y="Total_Sales", color=MAIN_COLOR, ax=ax)
    ax.set_title("Total Sales by Category")
    ax.set_xlabel("")
    ax.set_ylabel("Total Sales")
    for p in ax.patches:
        ax.annotate(f"{p.get_height():,.0f}", (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    return fig


def plot_profit_by_region(df):
    data = profit_by_region(df)
    colors = ["#2a9d8f" if v >= 0 else "#d1495b" for v in data["Total_Profit"]]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(data["Region"], data["Total_Profit"], color=colors)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Total Profit by Region (red = loss)")
    ax.set_ylabel("Total Profit")
    fig.tight_layout()
    return fig


def plot_monthly_sales(df):
    data = monthly_sales(df)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(data["Order YearMonth"], data["Total_Sales"], marker="o", color=MAIN_COLOR, linewidth=2)
    ax.set_title("Monthly Sales Trend")
    ax.set_ylabel("Total Sales")
    step = max(1, len(data) // 12)                    # show about 12 labels
    ax.set_xticks(range(0, len(data), step))
    ax.set_xticklabels(data["Order YearMonth"].iloc[::step], rotation=45, ha="right")
    fig.tight_layout()
    return fig


def plot_top_products(df, n=10):
    data = top_products(df, n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(data["Product Name"].str.slice(0, 45), data["Total_Sales"], color=MAIN_COLOR)
    ax.set_title(f"Top {n} Products by Sales")
    ax.set_xlabel("Total Sales")
    fig.tight_layout()
    return fig


def plot_discount_vs_sales(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sample = df.sample(min(len(df), 3000), random_state=1)          # keeps the scatter readable
    axes[0].scatter(sample["Discount"], sample["Sales_Capped"], alpha=0.35, color=MAIN_COLOR, s=12)
    axes[0].set_title("Discount vs Sales (each dot = one order line)")
    axes[0].set_xlabel("Discount")
    axes[0].set_ylabel("Sales (capped)")
    avg = discount_vs_sales(df)
    axes[1].plot(avg["Discount"], avg["Average_Sales"], marker="o", color="#e07a5f")
    axes[1].set_title("Average Sales at Each Discount Level")
    axes[1].set_xlabel("Discount")
    axes[1].set_ylabel("Average Sales")
    fig.tight_layout()
    return fig


ALL_CHARTS = {
    "sales_by_category": plot_sales_by_category,
    "profit_by_region": plot_profit_by_region,
    "monthly_sales_trend": plot_monthly_sales,
    "top_10_products": plot_top_products,
    "discount_vs_sales": plot_discount_vs_sales,
}


def save_all_charts(df) -> list:
    """Save the five required charts as PNG files in outputs/charts/."""
    ensure_output_dirs()
    saved = []
    for name, func in ALL_CHARTS.items():
        fig = func(df)
        path = CHART_DIR / f"{name}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved.append(path)
    return saved


def export_clean_data(df: pd.DataFrame, path=CLEANED_CSV):
    ensure_output_dirs()
    df.to_csv(path, index=False)
    return Path(path)


# ------------------------------------------------------------ run alone
def main():
    from modules.data_loader import load_raw_data

    raw, source, is_sample = load_raw_data()
    print(f"Data source: {source}" + ("   (SYNTHETIC SAMPLE - not real results!)" if is_sample else ""))
    print("\n--- Dataset information ---")
    print(dataset_info(raw).to_string(index=False))
    print("\n--- Missing values (raw) ---")
    print(missing_summary(raw).head(8).to_string(index=False))
    clean, report = clean_data(raw)
    print("\n--- Cleaning log ---")
    for line in report["log"]:
        print(" *", line)
    print("\n--- Outlier report (IQR) ---")
    print(report["outliers"].to_string(index=False))
    print("\n--- Sales by category ---")
    print(sales_by_category(clean).round(2).to_string(index=False))
    path = export_clean_data(clean)
    print(f"\nCleaned data saved to: {path}")
    for p in save_all_charts(clean):
        print("Chart saved:", p)


if __name__ == "__main__":
    main()
