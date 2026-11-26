"""pages/8_Insights.py  -  Key findings and business recommendations (built from your data)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from modules import insights
from modules.ui import setup_page

raw, df, report, source, is_sample = setup_page(
    "Insights and Recommendations", "💡", "What the analysis found and what the business should do about it")


@st.cache_data(show_spinner="Analysing the data and running the models ...")
def get_sections(include_models, signature):
    """`signature` refreshes the cache when the dataset changes."""
    from modules.ui import load_data
    return insights.build_insights(load_data()[1], include_models)


include_models = st.checkbox("Include results of the regression, decision tree and Apriori models", value=True,
                             help="Untick for a faster page; the models are trained once and then cached.")
try:
    sections = get_sections(include_models, f"{source}:{len(df)}")
except Exception as e:                                                   # noqa: BLE001
    st.error(f"Could not build the insights: {e}")
    st.stop()

st.subheader("Summary")
for s in sections:
    st.markdown(f"- **{s['title']}:** {s['headline']}")

for s in sections:
    st.divider()
    st.subheader(s["title"])
    st.markdown(f"**Finding.** {s['finding']}")
    st.success(f"**Recommendation.** {s['recommendation']}")
    if s["table"] is not None:
        with st.expander("Supporting numbers"):
            st.dataframe(s["table"], hide_index=True)

st.divider()
st.download_button("Download this report (.md)",
                   insights.to_markdown(sections, source, is_sample).encode("utf-8"),
                   file_name="sales_insights_report.md", mime="text/markdown")
st.caption("Every sentence above is generated from your dataset by simple rules, so it updates when the data changes. "
           "The recommendations are suggestions to discuss, not guarantees.")
