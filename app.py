"""
app.py  -  HOME DASHBOARD
Start the whole project with:   streamlit run app.py
The six practicals are the pages listed in the sidebar (files in the pages/ folder).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

from modules import data_wrangling as dw
from modules.ui import setup_page, show_fig

raw, df, report, source, is_sample = setup_page(
    "Sales Forecasting & Business Intelligence", "📊",
    "Retail analytics: data warehouse, OLAP, data wrangling, regression, association rules, decision trees")

# ------------------------------------------------------------- KPI cards
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Sales", f"${df['Sales'].sum():,.0f}")
c2.metric("Total Profit", f"${df['Profit'].sum():,.0f}")
c3.metric("Total Orders", f"{df['Order ID'].nunique():,}")
c4.metric("Total Customers", f"{df['Customer ID'].nunique():,}")

st.caption(f"Data source: **{source}**  |  Order dates: {df['Order Date'].min():%d %b %Y} to "
           f"{df['Order Date'].max():%d %b %Y}  |  Overall profit margin: "
           f"{df['Profit'].sum() / df['Sales'].sum():.1%}")

# ------------------------------------------------------------- charts
st.subheader("Sales overview")
left, right = st.columns(2)
with left:
    show_fig(dw.plot_sales_by_category(df))
with right:
    show_fig(dw.plot_profit_by_region(df))
show_fig(dw.plot_monthly_sales(df))
left, right = st.columns(2)
with left:
    show_fig(dw.plot_top_products(df))
with right:
    yearly = df.groupby("Order Year", as_index=False)[["Sales", "Profit"]].sum().set_index("Order Year")
    st.markdown("**Yearly sales and profit**")
    st.bar_chart(yearly)
    st.dataframe(yearly.round(2))

# ------------------------------------------------------------- guide
st.subheader("The six practicals")
st.markdown("""
| # | Page (sidebar) | What it demonstrates |
|---|---|---|
| 1 | **Data Warehouse** | Fact and dimension tables, Star / Snowflake / Star-Constellation schemas, data marts |
| 2 | **OLAP Analysis** | Roll-up, drill-down, slice, dice, pivot, data cube (SQL) |
| 3 | **Data Wrangling** | Cleaning, outliers, transformation, aggregation, visualisation |
| 4 | **Regression** | Simple, multiple, polynomial and logistic regression + sales forecast |
| 5 | **Association Analysis** | Apriori market-basket analysis: support, confidence, lift |
| 6 | **Decision Tree** | Entropy / Gini decision-tree classification of High vs Low sales |
""")
st.info("Use the sidebar to open each practical. Practicals 3-6 always work from the CSV file; "
        "Practicals 1-2 can also run on PostgreSQL (switch 'Data mode' in the sidebar).")
