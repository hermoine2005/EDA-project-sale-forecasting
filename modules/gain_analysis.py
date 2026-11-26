"""
modules/gain_analysis.py  -  PRACTICAL 8: Gain Ratio and Gini Index (attribute selection measures)

Ranks every attribute of the Superstore data by how well it separates High Sales from Low Sales:
Entropy, Information Gain (ID3), Split Info, Gain Ratio (C4.5), Gini Index and Gini Gain (CART).
Also includes a database-connected version that computes the same numbers from PostgreSQL.

Run on its own:   python modules/gain_analysis.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from modules.decision_tree import entropy, gini
from modules.utils import add_sales_class

CATEGORICAL_ATTRS = ["Category", "Sub-Category", "Region", "Segment", "Ship Mode"]
NUMERIC_ATTRS = ["Quantity", "Discount", "Order Month"]

THEORY = {
    "Information Gain (ID3)": "Gain(A) = Entropy(D) - sum(|Dj|/|D| * Entropy(Dj)). Biased towards attributes with MANY values.",
    "Split Info": "SplitInfo(A) = -sum(|Dj|/|D| * log2(|Dj|/|D|)). Measures how broadly and evenly the attribute splits the data.",
    "Gain Ratio (C4.5)": "GainRatio(A) = Gain(A) / SplitInfo(A). Corrects the bias of information gain towards "
                         "attributes with many distinct values. Higher = better split.",
    "Gini Index (CART)": "Gini(D) = 1 - sum(p_i^2). Gini of a split = sum(|Dj|/|D| * Gini(Dj)). "
                         "The attribute with the LOWEST split-Gini (highest Gini gain) is chosen.",
}


def split_info(series) -> float:
    p = pd.Series(series).value_counts(normalize=True).to_numpy()
    return float(-(p * np.log2(p)).sum())


def evaluate_attribute(d: pd.DataFrame, attr: str, target="High_Sales", bins=4) -> dict:
    """All attribute-selection measures for one attribute. Numeric columns with many values are binned."""
    col = d[attr]
    if pd.api.types.is_numeric_dtype(col) and col.nunique() > 12:
        col = pd.qcut(col, q=bins, duplicates="drop").astype(str)
    parent_h, parent_g = entropy(d[target]), gini(d[target])
    w_h = w_g = 0.0
    for _, part in d.groupby(col):
        w = len(part) / len(d)
        w_h += w * entropy(part[target])
        w_g += w * gini(part[target])
    gain = parent_h - w_h
    si = split_info(col)
    return {"Attribute": attr, "Distinct values": int(col.nunique()), "Entropy(parent)": parent_h,
            "Entropy(split)": w_h, "Information Gain": gain, "Split Info": si,
            "Gain Ratio": gain / si if si > 0 else 0.0,
            "Gini(parent)": parent_g, "Gini Index (split)": w_g, "Gini Gain": parent_g - w_g}


def rank_attributes(df: pd.DataFrame, attributes=None, threshold=None) -> tuple:
    """Return (ranking_table, threshold). Table sorted by Gain Ratio (best first)."""
    d, thr = add_sales_class(df, threshold)
    attrs = attributes or [a for a in CATEGORICAL_ATTRS + NUMERIC_ATTRS if a in d.columns]
    table = pd.DataFrame([evaluate_attribute(d, a) for a in attrs])
    table = table.sort_values("Gain Ratio", ascending=False).reset_index(drop=True)
    table.insert(0, "Rank (Gain Ratio)", range(1, len(table) + 1))
    table["Rank (Gini)"] = table["Gini Index (split)"].rank(method="min").astype(int)
    return table, thr


def split_detail(df: pd.DataFrame, attr: str) -> pd.DataFrame:
    """Worked example: per-value entropy and gini for one attribute (like a textbook table)."""
    d, _ = add_sales_class(df)
    rows = []
    for v, part in d.groupby(attr):
        rows.append({attr: v, "Rows": len(part), "High Sales": int(part["High_Sales"].sum()),
                     "Low Sales": int((1 - part["High_Sales"]).sum()), "Weight": round(len(part) / len(d), 4),
                     "Entropy": round(entropy(part["High_Sales"]), 4), "Gini": round(gini(part["High_Sales"]), 4)})
    return pd.DataFrame(rows)


# ------------------------------------------------ database-connected version
GAIN_SQL = """
SELECT {col} AS attr_value,
       COUNT(*) AS n,
       SUM(CASE WHEN f.sales > (SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY sales) FROM fact_sales) THEN 1 ELSE 0 END) AS high_n
FROM fact_sales f
JOIN dim_customer c ON f.customer_key = c.customer_key
JOIN dim_product  p ON f.product_key  = p.product_key
JOIN dim_region   r ON f.region_key   = r.region_key
GROUP BY {col}
"""
DB_ATTRS = {"Category": "p.category", "Sub-Category": "p.sub_category", "Segment": "c.segment", "Region": "r.region"}


def rank_attributes_from_db(engine) -> pd.DataFrame:
    """Gain ratio / gini from the PostgreSQL warehouse: SQL does the counting, Python does the formulas."""
    from sqlalchemy import text

    rows = []
    for name, col in DB_ATTRS.items():
        with engine.connect() as conn:
            counts = pd.read_sql(text(GAIN_SQL.format(col=col)), conn)
        n_total, high_total = counts["n"].sum(), counts["high_n"].sum()

        def h(p):  # entropy of a 2-class node
            return 0.0 if p in (0, 1) else float(-(p * np.log2(p) + (1 - p) * np.log2(1 - p)))
        parent_h, parent_g = h(high_total / n_total), 1 - ((high_total / n_total) ** 2 + (1 - high_total / n_total) ** 2)
        w = counts["n"] / n_total
        p = counts["high_n"] / counts["n"]
        w_h = float((w * p.map(h)).sum())
        w_g = float((w * (1 - (p ** 2 + (1 - p) ** 2))).sum())
        si = float(-(w * np.log2(w)).sum())
        rows.append({"Attribute": name, "Information Gain": parent_h - w_h, "Split Info": si,
                     "Gain Ratio": (parent_h - w_h) / si if si else 0.0, "Gini Index (split)": w_g,
                     "Gini Gain": parent_g - w_g})
    return pd.DataFrame(rows).sort_values("Gain Ratio", ascending=False).reset_index(drop=True)


def plot_ranking(table: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col, color in zip(axes, ["Information Gain", "Gain Ratio", "Gini Gain"], ["#1f7a8c", "#e4572e", "#6a994e"]):
        data = table.sort_values(col)
        ax.barh(data["Attribute"], data[col], color=color)
        ax.set_title(col)
    fig.tight_layout()
    return fig


def main():
    from modules.data_loader import load_clean_data

    df, _, source, is_sample = load_clean_data()
    print("Data source:", source, "(SYNTHETIC - numbers below are NOT real results)" if is_sample else "")
    table, thr = rank_attributes(df)
    print(f"\nHigh Sales = Sales > {thr:.2f} (median)\n")
    cols = ["Rank (Gain Ratio)", "Attribute", "Distinct values", "Information Gain", "Split Info", "Gain Ratio",
            "Gini Index (split)", "Gini Gain"]
    print(table[cols].round(4).to_string(index=False))
    best = table.iloc[0]
    print(f"\nBest root attribute by Gain Ratio: {best['Attribute']}")
    print(f"Best root attribute by Gini Index: {table.sort_values('Gini Index (split)').iloc[0]['Attribute']}")
    try:
        from database.connection import get_engine, test_connection
        ok, msg = test_connection()
        if ok:
            print("\nFrom PostgreSQL warehouse:\n", rank_attributes_from_db(get_engine()).round(4).to_string(index=False))
        else:
            print("\n(PostgreSQL not connected - database version skipped.)")
    except Exception:                                                    # noqa: BLE001
        print("\n(PostgreSQL libraries/connection not available - database version skipped.)")


if __name__ == "__main__":
    main()
