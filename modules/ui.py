"""
modules/ui.py
Small helpers shared by app.py and every file in pages/ :
page setup, data loading (cached), data-mode switch (CSV / PostgreSQL), charts.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import streamlit as st

from modules.data_loader import load_raw_data
from modules.data_wrangling import clean_data

CSS = """
<style>
.block-container {padding-top: 1.6rem;}
[data-testid="stMetric"] {background: rgba(31,122,140,0.08); border: 1px solid rgba(31,122,140,0.25);
    padding: 14px 16px; border-radius: 12px;}
h1, h2, h3 {letter-spacing: -0.01em;}
</style>
"""

CSV_MODE = "CSV mode (no database)"
PG_MODE = "PostgreSQL mode"


@st.cache_data(show_spinner="Loading and cleaning the dataset ...")
def load_data():
    """Returns (raw_df, clean_df, cleaning_report, source_name, is_sample). Cached between page visits."""
    raw, source, is_sample = load_raw_data()
    clean, report = clean_data(raw)
    return raw, clean, report, source, is_sample


def get_data():
    """Load the data, or show a friendly error and stop the page."""
    try:
        return load_data()
    except Exception as e:                                           # noqa: BLE001
        st.error(f"Could not load the dataset: {e}")
        st.info("Put the Sample Superstore CSV in the 'dataset' folder and name it superstore.csv (see README).")
        st.stop()


def setup_page(title, icon, subtitle=None):
    """Call FIRST in every page: sets the title, style and the sidebar data-source box."""
    st.set_page_config(page_title=f"{title} | Sales BI", page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title(f"{icon} {title}")
    if subtitle:
        st.caption(subtitle)
    raw, clean, report, source, is_sample = get_data()
    st.sidebar.markdown("### Dataset")
    if is_sample:
        st.sidebar.warning("SYNTHETIC SAMPLE DATA. Test only - results are not real. "
                           "Add dataset/superstore.csv for real results.")
    else:
        st.sidebar.success(f"Using real dataset: {source}")
    st.sidebar.caption(f"{len(clean):,} cleaned rows")
    if is_sample:
        st.warning("You are using the built-in SYNTHETIC sample data (made up for testing). "
                   "Do not present these numbers as real results. Place the real Superstore CSV at "
                   "`dataset/superstore.csv` and refresh the page.")
    return raw, clean, report, source, is_sample


def choose_data_mode():
    """Sidebar switch. Returns True when PostgreSQL mode is selected. Remembered across pages."""
    options = [CSV_MODE, PG_MODE]
    choice = st.sidebar.radio("Data mode (warehouse / OLAP)", options,
                              index=st.session_state.get("_mode_idx", 0))
    st.session_state["_mode_idx"] = options.index(choice)
    return choice == PG_MODE


def get_engine_or_none(use_pg):
    """Return a SQLAlchemy engine in PostgreSQL mode, or None (CSV mode / connection problem)."""
    if not use_pg:
        return None
    try:
        from database.connection import get_engine, test_connection
    except Exception as e:                                           # noqa: BLE001
        st.sidebar.error(f"Database libraries missing: {e}")
        return None
    ok, message = test_connection()
    if not ok:
        st.sidebar.error(message)
        st.sidebar.info("Falling back to CSV mode.")
        return None
    st.sidebar.success("PostgreSQL connected")
    return get_engine()


def show_fig(fig):
    """Display a matplotlib figure and free its memory."""
    st.pyplot(fig)
    plt.close(fig)
