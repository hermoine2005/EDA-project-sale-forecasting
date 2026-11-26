"""pages/1_Data_Warehouse.py  -  PRACTICAL 1: Design Data Warehouse"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from modules import data_warehouse as dwh
from modules.ui import choose_data_mode, get_engine_or_none, load_data, setup_page
from modules.utils import SQL_DIR

raw, df, report, source, is_sample = setup_page(
    "Data Warehouse", "🏛️", "Practical 1 - dimensional modeling: star, snowflake and star-constellation schemas")


@st.cache_data(show_spinner="Building warehouse tables ...")
def build_everything():
    _, clean, _, _, _ = load_data()
    star = dwh.build_star_schema(clean)
    star["fact_shipping"] = dwh.build_fact_shipping(star)
    return star, dwh.build_snowflake_schema(star), dwh.build_sales_mart(star)


star, snow, mart = build_everything()
use_pg = choose_data_mode()
engine = get_engine_or_none(use_pg)

tabs = st.tabs(["Concepts", "Star Schema", "Snowflake Schema", "Star Constellation", "Data Mart",
                "SQL Scripts", "PostgreSQL"])

# ---------------------------------------------------------------- concepts
with tabs[0]:
    st.subheader("Dimensional modeling concepts")
    for title in ["Data Modeling", "Keys", "Types of Dimensions", "Types of Facts", "Granularity", "Measures",
                  "Data Mart", "Case Study"]:
        with st.expander(title, expanded=(title == "Data Modeling")):
            st.markdown(dwh.THEORY[title])

# ---------------------------------------------------------------- star
with tabs[1]:
    st.subheader("Star schema: Fact_Sales surrounded by 4 dimensions")
    st.code(dwh.STAR_DIAGRAM, language="text")
    cols = st.columns(5)
    for col, name in zip(cols, ["fact_sales", "dim_time", "dim_customer", "dim_product", "dim_region"]):
        col.metric(name, f"{len(star[name]):,} rows")
    pick = st.selectbox("Show table", ["fact_sales", "dim_time", "dim_customer", "dim_product", "dim_region"])
    st.dataframe(star[pick].head(100), hide_index=True)
    st.caption("Showing the first 100 rows. Grain of fact_sales: one row per order line item.")

# ---------------------------------------------------------------- snowflake
with tabs[2]:
    st.subheader("Snowflake schema: dimensions are normalised into sub-tables")
    st.code(dwh.SNOWFLAKE_DIAGRAM, language="text")
    pick = st.selectbox("Show snowflake table", list(snow))
    st.dataframe(snow[pick], hide_index=True)
    st.markdown("**Star vs Snowflake**")
    st.dataframe(dwh.STAR_VS_SNOWFLAKE, hide_index=True)

# ---------------------------------------------------------------- constellation
with tabs[3]:
    st.subheader("Star constellation (fact constellation): two fact tables share dimensions")
    st.code(dwh.CONSTELLATION_DIAGRAM, language="text")
    st.markdown("`fact_shipping` has a different grain (one row per **order**) and different measures "
                "(shipping days, line items, order sales).")
    st.dataframe(star["fact_shipping"].head(100), hide_index=True)

# ---------------------------------------------------------------- data mart
with tabs[4]:
    st.subheader("Sales data mart (Fact_Sales joined to all dimensions)")
    st.dataframe(mart.head(100), hide_index=True)
    st.markdown("""
Department data marts created as SQL views (`database/star_schema.sql`):
`mart_sales`, `mart_region_performance`, `mart_customer_summary`, `mart_product_performance`.
""")
    summary = mart.groupby("region", as_index=False).agg(total_sales=("sales", "sum"), total_profit=("profit", "sum"))
    st.markdown("**Example: region performance mart**")
    st.dataframe(summary.round(2), hide_index=True)

# ---------------------------------------------------------------- sql scripts
with tabs[5]:
    st.subheader("SQL scripts (in the database/ folder)")
    for fname, label in [("schema.sql", "schema.sql - star schema + fact constellation"),
                         ("snowflake_schema.sql", "snowflake_schema.sql - normalised dimensions"),
                         ("star_schema.sql", "star_schema.sql - data mart views")]:
        with st.expander(label):
            st.code((SQL_DIR / fname).read_text(encoding="utf-8"), language="sql")

# ---------------------------------------------------------------- postgres
with tabs[6]:
    st.subheader("PostgreSQL connection")
    if engine is None:
        st.info("Select **PostgreSQL mode** in the sidebar after you have created your .env file "
                "(see README Step 5). Until then everything on this page uses the CSV data.")
    else:
        st.success("Connected to PostgreSQL.")
        if st.button("Create / reload the warehouse in PostgreSQL"):
            from database.load_warehouse import load_warehouse
            logs = []
            try:
                with st.spinner("Loading the warehouse ..."):
                    counts = load_warehouse(df, engine, log=logs.append)
                st.success("Warehouse loaded successfully.")
                st.dataframe(pd.DataFrame({"Table": list(counts), "Rows": list(counts.values())}), hide_index=True)
                st.code("\n".join(logs))
            except Exception as e:                                       # noqa: BLE001
                st.error(f"Loading failed: {str(e).splitlines()[0] if str(e) else e}")
                st.code("\n".join(logs))

        from sqlalchemy import text
        tables = ["fact_sales", "fact_shipping", "dim_time", "dim_customer", "dim_product", "dim_region",
                  "snow_dim_category", "snow_dim_subcategory", "snow_dim_product", "snow_dim_country",
                  "snow_dim_region", "snow_dim_state", "snow_dim_city", "mart_sales", "mart_region_performance",
                  "mart_customer_summary", "mart_product_performance"]
        pick = st.selectbox("Browse a table or view stored in PostgreSQL", tables)
        try:
            with engine.connect() as conn:
                total = conn.execute(text(f"SELECT COUNT(*) FROM {pick}")).scalar()
                preview = pd.read_sql(text(f"SELECT * FROM {pick} LIMIT 100"), conn)
            st.caption(f"{pick}: {total:,} rows (showing up to 100)")
            st.dataframe(preview, hide_index=True)
        except Exception:                                                # noqa: BLE001
            st.warning("That table does not exist yet. Click 'Create / reload the warehouse in PostgreSQL' first.")
