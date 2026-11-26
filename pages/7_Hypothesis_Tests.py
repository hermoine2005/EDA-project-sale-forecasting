"""pages/7_Hypothesis_Tests.py  -  PRACTICAL 7: Z-test, T-test, F-test, Chi-square test"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from modules import hypothesis_tests as ht
from modules.ui import setup_page, show_fig

raw, df, report, source, is_sample = setup_page(
    "Hypothesis Tests", "🧪", "Practical 7 - Z-test, T-test, F-test and Chi-square test on the sales data")

with st.expander("Concepts: H0, H1, p-value, Z / T / F / Chi-square"):
    for k, v in ht.THEORY.items():
        st.markdown(f"**{k}** - {v}")

alpha = st.sidebar.select_slider("Significance level (alpha)", [0.01, 0.05, 0.10], value=0.05)
ALT = {"two-sided (!=)": "two-sided", "right-tailed (>)": "greater", "left-tailed (<)": "less"}


def show(res, kind):
    st.markdown(f"**H0:** {res['H0']}  \n**H1:** {res['H1']}")
    a, b, c, d = st.columns(4)
    a.metric(res["statistic_name"], f"{res['statistic']:.4f}")
    b.metric("p-value", f"{res['p_value']:.4g}")
    c.metric("Critical value", f"{res['critical_value']:.4f}" if res["critical_value"] is not None else "-")
    d.metric("Alpha", f"{res['alpha']}")
    (st.error if res["reject_H0"] else st.success)(
        f"Decision: {res['decision']}  (p = {res['p_value']:.4g} {'<' if res['reject_H0'] else '>='} alpha = {res['alpha']})")
    for k, v in res["details"].items():
        if hasattr(v, "shape"):
            st.markdown(f"**{k}**")
            st.dataframe(v)
    st.caption("  |  ".join(f"{k}: {v:.4g}" if isinstance(v, float) else f"{k}: {v}"
                            for k, v in res["details"].items() if not hasattr(v, "shape")))
    show_fig(ht.plot_test_distribution(res, kind))


tab_z, tab_t, tab_f, tab_c, tab_all = st.tabs(["Z-test", "T-test", "F-test", "Chi-square test", "Run all (summary)"])

# ---------------------------------------------------------------- Z
with tab_z:
    kind = st.radio("Z-test type", ["One-sample", "Two-sample"], horizontal=True, key="zk")
    col = st.selectbox("Numeric column", ht.NUMERIC_COLUMNS, key="zc")
    alt = ALT[st.selectbox("Alternative hypothesis", list(ALT), key="za")]
    if kind == "One-sample":
        mu0 = st.number_input("Hypothesised mean (mu0)", value=float(round(df[col].mean(), 2)), key="zmu")
        sigma = st.number_input("Population std (sigma) - 0 = use data std", value=float(round(df[col].std(), 2)), key="zs")
        res = ht.z_test_one_sample(df[col], mu0, sigma or None, alpha, alt)
    else:
        grp = st.selectbox("Group by", ht.GROUP_COLUMNS, key="zg")
        levels = sorted(df[grp].unique())
        g1 = st.selectbox("Group 1", levels, key="zg1")
        g2 = st.selectbox("Group 2", levels, index=min(1, len(levels) - 1), key="zg2")
        res = ht.z_test_two_sample(df[df[grp] == g1][col], df[df[grp] == g2][col], alpha, alt)
    show(res, "z")

# ---------------------------------------------------------------- T
with tab_t:
    kind = st.radio("T-test type", ["One-sample", "Two-sample (independent)", "Paired"], horizontal=True, key="tk")
    alt = ALT[st.selectbox("Alternative hypothesis", list(ALT), key="ta")]
    if kind == "One-sample":
        col = st.selectbox("Numeric column", ht.NUMERIC_COLUMNS, key="tc")
        mu0 = st.number_input("Hypothesised mean (mu0)", value=float(round(df[col].mean(), 2)), key="tmu")
        res = ht.t_test_one_sample(df[col], mu0, alpha, alt)
    elif kind.startswith("Two"):
        col = st.selectbox("Numeric column", ht.NUMERIC_COLUMNS, key="tc2")
        grp = st.selectbox("Group by", ht.GROUP_COLUMNS, key="tg")
        levels = sorted(df[grp].unique())
        g1 = st.selectbox("Group 1", levels, key="tg1")
        g2 = st.selectbox("Group 2", levels, index=min(1, len(levels) - 1), key="tg2")
        eq = st.checkbox("Assume equal variances (Student). Untick = Welch", value=False)
        res = ht.t_test_two_sample(df[df[grp] == g1][col], df[df[grp] == g2][col], eq, alpha, alt)
    else:
        years = sorted(df["Order Year"].unique())
        y1 = st.selectbox("Year A", years, index=0)
        y2 = st.selectbox("Year B", years, index=len(years) - 1)
        col = st.selectbox("Numeric column", ["Sales", "Profit", "Quantity"], key="tc3")
        st.caption("Pairs = mean of the column for every Sub-Category in year A vs year B.")
        pv = (df[df["Order Year"].isin([y1, y2])].pivot_table(index="Sub-Category", columns="Order Year",
                                                              values=col, aggfunc="mean").dropna())
        if y1 == y2 or pv.shape[0] < 3 or y1 not in pv or y2 not in pv:
            st.warning("Choose two different years that both have data.")
            st.stop()
        res = ht.t_test_paired(pv[y1], pv[y2], alpha, alt)
    show(res, "t")

# ---------------------------------------------------------------- F
with tab_f:
    kind = st.radio("F-test type", ["Two variances", "ANOVA (3+ group means)"], horizontal=True, key="fk")
    col = st.selectbox("Numeric column", ht.NUMERIC_COLUMNS, key="fc")
    grp = st.selectbox("Group by", ht.GROUP_COLUMNS, key="fg")
    if kind == "Two variances":
        levels = sorted(df[grp].unique())
        g1 = st.selectbox("Group 1", levels, key="fg1")
        g2 = st.selectbox("Group 2", levels, index=min(1, len(levels) - 1), key="fg2")
        res = ht.f_test_variance(df[df[grp] == g1][col], df[df[grp] == g2][col], alpha)
    else:
        res = ht.f_test_anova({g: p[col] for g, p in df.groupby(grp)}, alpha)
    show(res, "F")

# ---------------------------------------------------------------- Chi-square
with tab_c:
    kind = st.radio("Chi-square type", ["Test of independence", "Goodness of fit"], horizontal=True, key="ck")
    if kind == "Test of independence":
        cats = ["Category", "Sub-Category", "Region", "Segment", "Ship Mode"]
        c1 = st.selectbox("Variable 1", cats, index=0, key="cc1")
        c2 = st.selectbox("Variable 2", cats, index=2, key="cc2")
        if c1 == c2:
            st.warning("Choose two different variables.")
            st.stop()
        res = ht.chi_square_independence(df, c1, c2, alpha)
        st.caption(f"Cramer's V (strength of association, 0-1): {res['details']['cramers_v']:.3f}")
    else:
        c1 = st.selectbox("Variable", ["Segment", "Region", "Category", "Ship Mode"], key="cg")
        res = ht.chi_square_goodness_of_fit(df, c1, alpha=alpha)
        st.caption("Expected distribution: all categories equally likely.")
    show(res, "chi2")

# ---------------------------------------------------------------- all
with tab_all:
    import pandas as pd
    demo = ht.run_all_demo(df, alpha)
    st.dataframe(pd.DataFrame([{"Test": r["test"], "H0": r["H0"], "Statistic": f"{r['statistic_name']} = {r['statistic']:.4f}",
                                "p-value": f"{r['p_value']:.4g}", "Decision": r["decision"]} for r in demo.values()]),
                 hide_index=True)
    st.caption("One example of each test with default settings. Use the other tabs to choose your own columns.")
