"""pages/3_Data_Wrangling.py  -  PRACTICAL 3: Data Wrangling"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from modules import data_wrangling as dw
from modules.ui import setup_page, show_fig

raw, df, report, source, is_sample = setup_page(
    "Data Wrangling", "🧹", "Practical 3 - load, inspect, clean, transform, aggregate, export and visualise")

tabs = st.tabs(["Original dataset", "Missing values", "Cleaning steps", "Cleaned dataset", "Aggregation",
                "Visualizations"])

with tabs[0]:
    st.subheader("Original dataset (as loaded from the CSV)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{len(raw):,}")
    c2.metric("Columns", raw.shape[1])
    c3.metric("Duplicate rows (ignoring Row ID)",
              int(raw.drop(columns=[c for c in ["Row ID"] if c in raw.columns]).duplicated().sum()))
    st.dataframe(raw.head(100), hide_index=True)
    st.markdown("**Dataset information** (like `df.info()`)")
    st.dataframe(dw.dataset_info(raw), hide_index=True)
    st.markdown("**Statistical summary**")
    st.dataframe(raw.describe().round(2))

with tabs[1]:
    st.subheader("Missing value summary")
    left, right = st.columns(2)
    with left:
        st.markdown("**Before cleaning (original)**")
        st.dataframe(dw.missing_summary(raw), hide_index=True)
    with right:
        st.markdown("**After cleaning**")
        st.dataframe(dw.missing_summary(df[[c for c in raw.columns if c in df.columns]]), hide_index=True)
    total_missing = int(raw.isna().sum().sum())
    (st.success if total_missing == 0 else st.info)(f"The original file has {total_missing} missing cells.")

with tabs[2]:
    st.subheader("What the cleaning code did")
    for i, line in enumerate(report["log"], 1):
        st.markdown(f"{i}. {line}")
    st.markdown("**Outlier detection (IQR rule: Q1 - 1.5 x IQR, Q3 + 1.5 x IQR)**")
    st.dataframe(report["outliers"], hide_index=True)
    st.caption("Large orders are genuine sales, so they are not deleted. Capped copies are used for modelling.")
    fig_cols = st.columns(2)
    import matplotlib.pyplot as plt
    import seaborn as sns
    for col, name in zip(fig_cols, ["Sales", "Profit"]):
        with col:
            fig, ax = plt.subplots(figsize=(5, 3))
            sns.boxplot(x=df[name], ax=ax, color="#1f7a8c")
            ax.set_title(f"Box plot of {name} (dots = outliers)")
            show_fig(fig)

with tabs[3]:
    st.subheader("Cleaned and transformed dataset")
    st.markdown(f"**{len(df):,} rows x {df.shape[1]} columns.** New columns: Order Year, Order Quarter, Order Month, "
                "Shipping Days, Profit Margin, Discount Band, Sales_Capped, Profit_Capped ...")
    st.dataframe(df.head(100), hide_index=True)
    c1, c2 = st.columns(2)
    if c1.button("Save cleaned data to outputs/cleaned_data.csv"):
        try:
            path = dw.export_clean_data(df)
            st.success(f"Saved: {path}")
        except Exception as e:                                           # noqa: BLE001
            st.error(f"Could not save the file: {e}")
    c2.download_button("Download cleaned_data.csv", df.to_csv(index=False).encode("utf-8"),
                       file_name="cleaned_data.csv", mime="text/csv")

with tabs[4]:
    st.subheader("Data aggregation")
    a, b = st.columns(2)
    with a:
        st.markdown("**Sales by Category**")
        st.dataframe(dw.sales_by_category(df).round(2), hide_index=True)
        st.markdown("**Profit by Region**")
        st.dataframe(dw.profit_by_region(df).round(2), hide_index=True)
    with b:
        st.markdown("**Top 10 products by sales**")
        st.dataframe(dw.top_products(df).round(2), hide_index=True)
        st.markdown("**Average sales at each discount level**")
        st.dataframe(dw.discount_vs_sales(df).round(2), hide_index=True)

with tabs[5]:
    st.subheader("Visualizations")
    a, b = st.columns(2)
    with a:
        show_fig(dw.plot_sales_by_category(df))
    with b:
        show_fig(dw.plot_profit_by_region(df))
    show_fig(dw.plot_monthly_sales(df))
    show_fig(dw.plot_top_products(df))
    show_fig(dw.plot_discount_vs_sales(df))
    if st.button("Save all 5 charts as PNG files (outputs/charts/)"):
        try:
            saved = dw.save_all_charts(df)
            st.success(f"Saved {len(saved)} charts in {saved[0].parent}")
        except Exception as e:                                           # noqa: BLE001
            st.error(f"Could not save charts: {e}")
