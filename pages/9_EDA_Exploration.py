"""pages/7_EDA_Exploration.py  -  Exploratory Data Analysis (EDA)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from modules import eda
from modules.ui import setup_page, show_fig

raw, df, report, source, is_sample = setup_page(
    "EDA Exploration", "🔎", "Summary statistics, distributions, correlations and group comparisons")

with st.expander("Concepts used on this page"):
    for k, v in eda.THEORY.items():
        st.markdown(f"**{k}** - {v}")

tabs = st.tabs(["Summary statistics", "Distributions", "Correlation", "Group comparison", "Discount effect",
                "Time patterns"])

# ------------------------------------------------------------ summary stats
with tabs[0]:
    st.subheader("Summary statistics of the numeric columns")
    stats = eda.summary_statistics(df)
    st.dataframe(stats, hide_index=True)
    skewed = stats[stats["skewness"].abs() > 1]["Column"].tolist()
    if skewed:
        st.info("Strongly skewed columns (|skewness| > 1): " + ", ".join(skewed) +
                ". For these the mean is pulled away from the median by a few extreme values.")
    st.caption("Profit Margin and Shipping Days are calculated columns created during data wrangling.")
    st.subheader("Rows by a text column")
    col = st.selectbox("Column", ["Category", "Sub-Category", "Region", "Segment", "Ship Mode", "State"])
    st.dataframe(eda.categorical_summary(df, col), hide_index=True)

# ------------------------------------------------------------ distributions
with tabs[1]:
    st.subheader("Histograms (distribution of values)")
    c1, c2, c3 = st.columns(3)
    column = c1.selectbox("Column", ["Sales", "Profit", "Quantity", "Discount", "Shipping Days", "Profit Margin"])
    bins = c2.slider("Number of bins", 10, 100, 40, 5)
    log = c3.checkbox("Log scale (Sales only)", value=(column == "Sales"),
                      help="Useful for very skewed data; ignored for columns with negative values.")
    log_ok = log and column == "Sales"
    show_fig(eda.plot_histogram(df, column, bins, log_ok))
    st.subheader("Box plot by group")
    b1, b2 = st.columns(2)
    value = b1.selectbox("Value", ["Profit", "Sales", "Discount"], key="box_value")
    by = b2.selectbox("Group by", ["Category", "Region", "Segment", "Ship Mode", "Sub-Category"], key="box_by")
    show_fig(eda.plot_boxplot(df, value, by))

# ------------------------------------------------------------ correlation
with tabs[2]:
    st.subheader("Correlation between numeric variables")
    method = st.radio("Method", ["pearson", "spearman"], horizontal=True,
                      help="Spearman uses ranks, so it is less affected by extreme values.")
    corr = eda.correlation_matrix(df, method)
    left, right = st.columns([3, 2])
    with left:
        show_fig(eda.plot_correlation_heatmap(corr))
    with right:
        st.markdown("**Strongest relationships**")
        st.dataframe(eda.strongest_correlations(corr), hide_index=True)
        st.caption("Profit Margin = Profit / Sales, so its link with Discount and Profit is partly built in. "
                   "Correlation is not causation.")
    st.subheader("Scatter plot of any two variables")
    s1, s2 = st.columns(2)
    x = s1.selectbox("X axis", eda.NUMERIC_COLUMNS, index=2)
    y = s2.selectbox("Y axis", eda.NUMERIC_COLUMNS, index=3)
    show_fig(eda.plot_scatter(df, x, y))

# ------------------------------------------------------------ group comparison
with tabs[3]:
    st.subheader("Compare groups")
    c1, c2 = st.columns(2)
    by = c1.selectbox("Group by", ["Category", "Sub-Category", "Region", "Segment", "Ship Mode", "Order Year",
                                   "Order Quarter"])
    metric = c2.selectbox("Chart metric", eda.METRICS)
    g = eda.group_summary(df, by)
    st.dataframe(eda.format_group_summary(g), hide_index=True)
    show_fig(eda.plot_group_bars(g, by, metric))
    st.subheader("Region x category heatmap")
    value = st.selectbox("Value", ["Profit", "Sales", "Quantity"], key="pivot_value")
    show_fig(eda.plot_pivot_heatmap(eda.pivot_heatmap_data(df, "Region", "Category", value),
                                    f"Total {value.lower()}: region x category"))

# ------------------------------------------------------------ discount effect
with tabs[4]:
    st.subheader("Does discounting hurt profit?")
    de = eda.discount_effect(df)
    st.dataframe(eda.format_group_summary(de), hide_index=True)
    show_fig(eda.plot_group_bars(de, "Discount Band", "Profit Margin"))
    show_fig(eda.plot_scatter(df, "Discount", "Profit"))

# ------------------------------------------------------------ time patterns
with tabs[5]:
    st.subheader("Seasonality and trend")
    show_fig(eda.plot_seasonality(df))
    yearly = eda.group_summary(df, "Order Year").sort_values("Order Year")
    st.markdown("**Sales and profit by year**")
    st.bar_chart(yearly.set_index("Order Year")[["Total Sales", "Total Profit"]])

st.divider()
if st.button("Save the main EDA charts as PNG files (outputs/charts/)"):
    try:
        saved = eda.save_eda_charts(df)
        st.success(f"Saved {len(saved)} charts in {saved[0].parent}")
    except Exception as e:                                               # noqa: BLE001
        st.error(f"Could not save the charts: {e}")
