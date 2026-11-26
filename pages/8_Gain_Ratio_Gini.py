"""pages/8_Gain_Ratio_Gini.py  -  PRACTICAL 8: Gain Ratio and Gini Index (with database connection)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from modules import gain_analysis as ga
from modules.ui import choose_data_mode, get_engine_or_none, setup_page, show_fig

raw, df, report, source, is_sample = setup_page(
    "Gain Ratio & Gini Index", "📐", "Practical 8 - attribute selection measures (CSV or PostgreSQL)")

with st.expander("Concepts: Information Gain, Gain Ratio, Gini Index"):
    for k, v in ga.THEORY.items():
        st.markdown(f"**{k}** - {v}")

use_pg = choose_data_mode()
engine = get_engine_or_none(use_pg)

table, thr = ga.rank_attributes(df)
st.markdown(f"**Target:** High Sales = Sales greater than the median ({thr:,.2f}); otherwise Low Sales.")
best_gr, best_gini = table.iloc[0]["Attribute"], table.sort_values("Gini Index (split)").iloc[0]["Attribute"]
a, b = st.columns(2)
a.metric("Best root attribute (Gain Ratio)", best_gr)
b.metric("Best root attribute (Gini Index)", best_gini)

cols = ["Rank (Gain Ratio)", "Attribute", "Distinct values", "Information Gain", "Split Info", "Gain Ratio",
        "Gini Index (split)", "Gini Gain", "Rank (Gini)"]
st.subheader("Attribute ranking (from the CSV data)")
st.dataframe(table[cols].round(4), hide_index=True)
show_fig(ga.plot_ranking(table))
st.caption("Notice: Sub-Category has the highest Information Gain because it has many values; Gain Ratio "
           "penalises that with Split Info.")

st.subheader("Worked example for one attribute")
attr = st.selectbox("Attribute", table["Attribute"].tolist())
if attr in ga.CATEGORICAL_ATTRS:
    st.dataframe(ga.split_detail(df, attr), hide_index=True)
row = table[table["Attribute"] == attr].iloc[0]
st.code(f"Entropy(parent) = {row['Entropy(parent)']:.4f}\nEntropy(split)  = {row['Entropy(split)']:.4f}\n"
        f"Gain            = {row['Information Gain']:.4f}\nSplitInfo       = {row['Split Info']:.4f}\n"
        f"GainRatio       = Gain / SplitInfo = {row['Gain Ratio']:.4f}\n"
        f"Gini(parent)    = {row['Gini(parent)']:.4f}\nGini(split)     = {row['Gini Index (split)']:.4f}\n"
        f"Gini gain       = {row['Gini Gain']:.4f}")

st.subheader("Same analysis from the PostgreSQL warehouse")
if engine is None:
    st.info("Choose **PostgreSQL mode** in the sidebar (and load the warehouse) to compute these from the database.")
else:
    try:
        st.dataframe(ga.rank_attributes_from_db(engine).round(4), hide_index=True)
        st.caption("SQL does the counting (GROUP BY on the warehouse tables); Python applies the formulas.")
    except Exception as e:                                               # noqa: BLE001
        st.error(f"Database query failed: {e}")
