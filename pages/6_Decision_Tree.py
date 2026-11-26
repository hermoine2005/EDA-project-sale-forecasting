"""pages/6_Decision_Tree.py  -  PRACTICAL 6: Decision Tree Classification"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from modules import decision_tree as dt
from modules.ui import setup_page, show_fig

raw, df, report, source, is_sample = setup_page(
    "Decision Tree Classification", "🌳", "Practical 6 - classify each order line as High Sales or Low Sales")

# ------------------------------------------------------------- theory with real numbers
with st.expander("Concepts: Entropy, Information Gain, Gini Index (with a worked example from your data)"):
    for k, v in dt.THEORY.items():
        st.markdown(f"**{k}** - {v}")
    demo = dt.impurity_demo(df)
    st.markdown(f"**Worked example.** High Sales = Sales greater than the median ({demo['threshold']:,.2f}).")
    a, b, c = st.columns(3)
    a.metric("Entropy of whole dataset", f"{demo['parent_entropy']:.4f}")
    b.metric("Gini of whole dataset", f"{demo['parent_gini']:.4f}")
    c.metric(f"Information gain (split on {demo['split_column']})", f"{demo['info_gain']:.4f}")
    st.dataframe(demo["table"], hide_index=True)
    st.caption("Information gain = parent entropy - weighted average of the children's entropy.")

# ------------------------------------------------------------- controls
c1, c2, c3, c4 = st.columns(4)
criterion = c1.selectbox("Splitting criterion", ["gini", "entropy"],
                         format_func=lambda x: "Gini Index" if x == "gini" else "Entropy (Information Gain)")
max_depth = c2.slider("Maximum depth", 2, 8, 4)
min_leaf = c3.slider("Minimum samples per leaf", 5, 100, 20, 5)
test_size = c4.slider("Test set size", 0.1, 0.5, 0.2, 0.05)
st.markdown("**Target:** High Sales / Low Sales (above / below the median sales value). "
            "**Features:** Quantity, Discount, Order Month, Category, Sub-Category, Region, Segment, Ship Mode.")

if st.button("Train decision tree", type="primary"):
    try:
        with st.spinner("Training ..."):
            res = dt.train_tree(df, criterion, max_depth, min_leaf, test_size)
    except Exception as e:                                               # noqa: BLE001
        st.error(f"Training failed: {e}")
        st.stop()
    st.success("Decision tree trained successfully.")

    st.subheader("Model evaluation (test set)")
    cols = st.columns(4)
    for col, key in zip(cols, ["Accuracy", "Precision", "Recall", "F1-score"]):
        col.metric(key, f"{res['metrics'][key]:.2%}")
    gap = res["train_accuracy"] - res["metrics"]["Accuracy"]
    st.caption(f"Training accuracy {res['train_accuracy']:.2%} vs test accuracy {res['metrics']['Accuracy']:.2%} "
               f"(gap {gap:+.2%}; a large gap means over-fitting - reduce the depth).")

    left, right = st.columns(2)
    with left:
        show_fig(dt.plot_confusion(res["confusion"], criterion))
    with right:
        st.markdown("**Predictions (first 10 test rows)**")
        st.dataframe(res["predictions"], hide_index=True)
        st.markdown("**Most important features**")
        st.dataframe(res["importance"].head(10), hide_index=True)

    st.subheader("The decision tree")
    show_fig(dt.plot_decision_tree(res))
    with st.expander("Tree as text rules (full tree)"):
        st.code(res["rules_text"])
else:
    st.caption("Choose the settings and press **Train decision tree**.")
