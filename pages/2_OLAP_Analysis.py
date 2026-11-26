"""pages/2_OLAP_Analysis.py  -  PRACTICAL 2: OLAP (Roll-up, Drill-down, Slice, Dice, Pivot, Cube)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from modules import olap_analysis as olap
from modules.ui import choose_data_mode, get_engine_or_none, setup_page

raw, df, report, source, is_sample = setup_page(
    "OLAP Analysis", "🧊", "Practical 2 - analyse the warehouse along Time, Region and Product dimensions")


@st.cache_data(show_spinner="Preparing the sales cube ...")
def get_mart():
    from modules.ui import load_data
    return olap.make_mart(load_data()[1])


mart = get_mart()
use_pg = choose_data_mode()
engine = get_engine_or_none(use_pg)
st.markdown(f"**Running on:** {'PostgreSQL (SQL queries)' if engine is not None else 'CSV mode (pandas, same logic as the SQL)'}")


def run(label, func, *args, **kwargs):
    """Run an OLAP function; show a friendly error if the database has no warehouse yet."""
    try:
        return func(*args, mart=mart, engine=engine, **kwargs)
    except Exception as e:                                               # noqa: BLE001
        st.error(f"{label} failed: {str(e).splitlines()[0]}")
        st.info("In PostgreSQL mode, first load the warehouse: page 'Data Warehouse' > PostgreSQL tab, "
                "or run `python database/load_warehouse.py`.")
        st.stop()


years = sorted(int(y) for y in mart["year"].unique())
categories = sorted(mart["category"].unique())
regions = sorted(mart["region"].unique())

tabs = st.tabs(["Roll-up", "Drill-down", "Slice", "Dice", "Pivot", "Data Cube"])

with tabs[0]:
    st.subheader("Roll-up: summarise upward (year, region)")
    st.caption("Rows with ALL REGIONS are yearly sub-totals; the last row is the grand total.")
    res = run("Roll-up", olap.rollup)
    st.dataframe(res, hide_index=True)
    detail = res[(res["year"] != "ALL YEARS") & (res["region"] != "ALL REGIONS")]
    st.bar_chart(detail.pivot(index="year", columns="region", values="total_sales"))
    if engine is not None:
        with st.expander("SQL used"):
            st.code(olap.SQL["rollup"].strip(), language="sql")

with tabs[1]:
    st.subheader("Drill-down: year > quarter > month")
    year = st.selectbox("Choose a year to drill into", years, index=len(years) - 1, key="drill_year")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Level 1: Year**")
        y = run("Drill-down (year)", olap.drilldown, "year")
        st.dataframe(y, hide_index=True)
    with c2:
        st.markdown(f"**Level 2: Quarters of {year}**")
        q = run("Drill-down (quarter)", olap.drilldown, "quarter", year=year)
        st.dataframe(q, hide_index=True)
    with c3:
        st.markdown(f"**Level 3: Months of {year}**")
        mth = run("Drill-down (month)", olap.drilldown, "month", year=year)
        st.dataframe(mth[["month", "month_name", "total_sales", "total_profit"]], hide_index=True)
    st.line_chart(mth.set_index("month_name")["total_sales"])
    if engine is not None:
        with st.expander("SQL used"):
            st.code(olap.SQL["drill_month"].strip(), language="sql")

with tabs[2]:
    st.subheader("Slice: fix ONE dimension (Year)")
    year = st.selectbox("Year", years, index=len(years) - 1, key="slice_year")
    res = run("Slice", olap.slice_cube, year)
    st.dataframe(res, hide_index=True)
    st.bar_chart(res.pivot(index="region", columns="category", values="total_sales"))
    if engine is not None:
        with st.expander("SQL used"):
            st.code(olap.SQL["slice"].strip(), language="sql")

with tabs[3]:
    st.subheader("Dice: choose values on several dimensions")
    c1, c2, c3 = st.columns(3)
    sel_years = c1.multiselect("Years", years, default=years[-2:])
    sel_cats = c2.multiselect("Categories", categories, default=categories[:2])
    sel_regs = c3.multiselect("Regions", regions, default=regions[:2])
    if not (sel_years and sel_cats and sel_regs):
        st.warning("Select at least one value in each box.")
    else:
        res = run("Dice", olap.dice_cube, sel_years, sel_cats, sel_regs)
        if res.empty:
            st.warning("No data for this combination.")
        else:
            st.dataframe(res, hide_index=True)
            st.bar_chart(res.groupby(["region", "category"])["total_sales"].sum().unstack())
    if engine is not None:
        with st.expander("SQL used"):
            st.code(olap.SQL["dice"].strip(), language="sql")

with tabs[4]:
    st.subheader("Pivot: regions (rows) x product categories (columns) - total sales")
    pv = run("Pivot", olap.pivot_table)
    st.dataframe(pv, hide_index=True)
    st.bar_chart(pv[pv["region"] != "Total"].set_index("region").drop(columns="Total"))

with tabs[5]:
    st.subheader("Data cube: every combination of Year, Region and Category")
    st.caption("'ALL' means that dimension is summed up. grouping_id 0 = most detailed, 7 = grand total.")
    cube = run("Data cube", olap.data_cube)
    level = st.selectbox("Show cuboid (grouping level)", list(olap.CUBE_LEVELS),
                         format_func=lambda k: f"{k}: {olap.CUBE_LEVELS[k]}")
    st.dataframe(cube[cube["grouping_id"] == level], hide_index=True)
    st.caption(f"The full cube has {len(cube):,} rows across 8 cuboids.")
    with st.expander("SQL used (CUBE operator)"):
        st.code(olap.SQL["cube"].strip(), language="sql")
