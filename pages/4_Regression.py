"""pages/4_Regression.py  -  PRACTICAL 4: Regression"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from modules import regression as rg
from modules.ui import setup_page, show_fig

raw, df, report, source, is_sample = setup_page(
    "Regression Analysis", "📈", "Practical 4 - simple, multiple, polynomial and logistic regression")

MODELS = ["Simple Linear Regression", "Multiple Linear Regression", "Polynomial Regression",
          "Logistic Regression", "Compare all regression models", "Sales Forecast (next months)"]

model_name = st.selectbox("Select the model", MODELS)
if model_name in rg.WHEN_TO_USE:
    st.info(f"**When to use:** {rg.WHEN_TO_USE[model_name]}")

c1, c2, c3 = st.columns(3)
test_size = c1.slider("Test set size", 0.1, 0.5, 0.2, 0.05, help="Share of rows kept aside to test the model")
feature = degree = months = None
if model_name in ("Simple Linear Regression", "Polynomial Regression", "Compare all regression models"):
    feature = c2.selectbox("Independent variable (X)", rg.SIMPLE_FEATURE_OPTIONS)
if model_name in ("Polynomial Regression", "Compare all regression models"):
    degree = c3.slider("Polynomial degree", 2, 5, 2)
if model_name.startswith("Sales Forecast"):
    months = c2.slider("Months to forecast", 3, 12, 6)

st.markdown("**Variables:** target (Y) = `Sales` with outliers capped. "
            "Features = Quantity, Discount, Order Month, Category, Region, Segment, Ship Mode. "
            "`Profit` is deliberately NOT used to predict Sales (data leakage).")


def show_regression_result(res):
    m = res["metrics"]
    cols = st.columns(4)
    for col, key in zip(cols, ["MAE", "MSE", "RMSE", "R2"]):
        col.metric(key if key != "R2" else "R² score", f"{m[key]:,.4f}" if key == "R2" else f"{m[key]:,.2f}")
    st.caption(f"Trained on {res['n_train']:,} rows, tested on {res['n_test']:,} rows. "
               "R² close to 1 is better; MAE/RMSE are in sales dollars (lower is better).")
    if "equation" in res:
        st.code(res["equation"])
    left, right = st.columns(2)
    with left:
        st.markdown("**Predictions on the test set (first 10)**")
        st.dataframe(res["predictions"], hide_index=True)
    with right:
        show_fig(rg.plot_actual_vs_predicted(res))
    if "coefficients" in res:
        st.markdown("**Coefficients** (effect of each feature on Sales, others held constant)")
        st.dataframe(res["coefficients"], hide_index=True)


if st.button("Train model", type="primary"):
    try:
        with st.spinner("Training ..."):
            if model_name == "Simple Linear Regression":
                res = rg.run_simple(df, feature, test_size)
                st.subheader("Results")
                show_regression_result(res)
            elif model_name == "Multiple Linear Regression":
                res = rg.run_multiple(df, test_size=test_size)
                st.subheader("Results")
                show_regression_result(res)
            elif model_name == "Polynomial Regression":
                res = rg.run_polynomial(df, feature, degree, test_size)
                st.subheader("Results")
                show_regression_result(res)
                simple = rg.run_simple(df, feature, test_size)
                show_fig(rg.plot_fit_line(df, simple, res))
            elif model_name == "Logistic Regression":
                res = rg.run_logistic(df, test_size=test_size)
                st.subheader("Results (classification)")
                st.markdown(f"Target: **High Sales** if Sales > {res['threshold']:,.2f} (the median), else **Low Sales**.")
                cols = st.columns(3)
                for col, key in zip(cols, ["Accuracy", "Precision", "Recall"]):
                    col.metric(key, f"{res['metrics'][key]:.2%}")
                left, right = st.columns(2)
                with left:
                    st.markdown("**Predictions (first 10)**")
                    st.dataframe(res["predictions"], hide_index=True)
                with right:
                    show_fig(rg.plot_confusion(res["confusion"]))
                tn, fp, fn, tp = res["confusion"].ravel()
                st.caption(f"Confusion matrix: {tp} true High, {tn} true Low, {fp} Low wrongly called High, "
                           f"{fn} High wrongly called Low.")
            elif model_name == "Compare all regression models":
                table, results = rg.compare_models(df, feature, degree, test_size)
                lg = rg.run_logistic(df, test_size=test_size)
                st.subheader("Model comparison")
                st.markdown("**Regression models (predicting Sales) - lower error / higher R² is better**")
                st.dataframe(table, hide_index=True)
                st.bar_chart(table.set_index("Model")[["R2"]])
                st.markdown("**Logistic regression (classifying High / Low Sales)** - a different task, "
                            "so it is compared with its own metrics")
                st.dataframe(pd.DataFrame([{"Model": "Logistic Regression",
                                            **{k: round(v, 4) for k, v in lg["metrics"].items()}}]), hide_index=True)
                show_fig(rg.plot_fit_line(df, results["simple"], results["polynomial"]))
            else:
                hist, fc, r2 = rg.forecast_monthly_sales(df, months)
                st.subheader("Sales forecast")
                st.caption(f"A straight line fitted to monthly sales (R² = {r2:.3f}). A low R² means the trend explains "
                           "little of the month-to-month variation; treat the forecast as indicative only.")
                show_fig(rg.plot_forecast(hist, fc))
                st.dataframe(fc.round(2), hide_index=True)
        st.success("Model trained successfully.")
    except Exception as e:                                               # noqa: BLE001
        st.error(f"Training failed: {e}")
else:
    st.caption("Choose a model and press **Train model**.")
