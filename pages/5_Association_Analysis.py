"""pages/5_Association_Analysis.py  -  PRACTICAL 5: Association Rules (Apriori)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from modules import association as ar
from modules.ui import setup_page, show_fig

raw, df, report, source, is_sample = setup_page(
    "Association Analysis", "🛒", "Practical 5 - market basket analysis with the Apriori algorithm (MLxtend)")

with st.expander("Concepts: support, confidence, lift, Apriori", expanded=False):
    for k, v in ar.THEORY.items():
        st.markdown(f"**{k}** - {v}")

c1, c2 = st.columns(2)
item_level = c1.selectbox("Items in each basket", list(ar.ITEM_LEVELS), help="Product Name is the most detailed.")
max_len = c2.slider("Largest itemset size", 2, 4, 3)
min_support = st.slider("Minimum support", 0.0005, 0.20, 0.002, 0.0005, format="%.4f",
                        help="Share of orders that must contain the itemset. Superstore has thousands of products, "
                             "so product-level support values are tiny.")
min_conf = st.slider("Minimum confidence", 0.05, 1.0, 0.30, 0.05)
st.caption(f"Basket = one Order ID; items = {item_level}. Engine: "
           f"{'MLxtend' if ar.HAS_MLXTEND else 'built-in fallback (MLxtend not installed)'}.")

if st.button("Generate frequent itemsets and rules", type="primary"):
    try:
        with st.spinner("Running Apriori ..."):
            res = ar.run_apriori(df, item_level, min_support, min_conf, max_len)
    except ValueError as e:
        st.error(str(e))
        st.stop()
    except Exception as e:                                               # noqa: BLE001
        st.error(f"Apriori failed: {e}")
        st.stop()

    freq, rules = res["frequent_itemsets"], res["rules"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Orders (baskets)", f"{res['n_orders']:,}")
    m2.metric("Distinct items", f"{res['basket'].shape[1]:,}")
    m3.metric("Frequent itemsets", f"{len(freq):,}")
    m4.metric("Rules", f"{len(rules):,}")

    st.subheader("Frequent itemsets")
    st.dataframe(freq[["itemset", "length", "support"]].round(4), hide_index=True)
    show_fig(ar.plot_top_itemsets(freq))

    st.subheader("Association rules (sorted by lift)")
    if rules.empty:
        st.warning("No rules at this confidence level. Lower the minimum confidence or minimum support.")
    else:
        st.dataframe(ar.rules_for_display(rules, 50), hide_index=True)
        top = rules.iloc[0]
        st.success(f"Strongest rule: customers who buy **{top['antecedent']}** also buy **{top['consequent']}** "
                   f"(support {top['support']:.4f}, confidence {top['confidence']:.1%}, lift {top['lift']:.2f}).")
        show_fig(ar.plot_rules_scatter(rules))
    with st.expander("Basket format (first 10 orders x 10 items, True = bought)"):
        st.dataframe(res["basket"].iloc[:10, :10])
else:
    st.caption("Set the thresholds and press the button.")
