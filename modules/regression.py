"""
modules/regression.py  -  PRACTICAL 4: Regression
Simple, Multiple, Polynomial (predict Sales)  +  Logistic (classify High / Low Sales)

Run on its own:   python modules/regression.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from modules.utils import (MODEL_CATEGORY_FEATURES, MODEL_NUMERIC_FEATURES, REG_TARGET, add_sales_class,
                           build_feature_matrix, regression_metrics)

RANDOM_STATE = 42
SIMPLE_FEATURE_OPTIONS = ["Quantity", "Discount", "Order Month"]

WHEN_TO_USE = {
    "Simple Linear Regression": "ONE independent variable (X) predicts a continuous number (Y). "
                                "Equation: Y = b0 + b1*X. Use for a quick trend, e.g. Sales vs Quantity.",
    "Multiple Linear Regression": "TWO OR MORE independent variables predict a continuous number. "
                                  "Equation: Y = b0 + b1*X1 + b2*X2 + ... Use when several factors "
                                  "(quantity, discount, region, category) drive sales.",
    "Polynomial Regression": "The relationship is CURVED, not a straight line. X is expanded into X, X^2, X^3 ... "
                             "and a linear model is fitted on them. Use when a straight line under-fits.",
    "Logistic Regression": "The target is a CATEGORY (here High Sales / Low Sales), not a number. It outputs a "
                           "probability between 0 and 1 using the sigmoid function. It is a CLASSIFICATION algorithm.",
}


def _split(X, y, test_size):
    return train_test_split(X, y, test_size=test_size, random_state=RANDOM_STATE)


def _prediction_table(y_test, y_pred, n=10):
    t = pd.DataFrame({"Actual Sales": np.asarray(y_test), "Predicted Sales": np.asarray(y_pred)})
    t["Error"] = t["Predicted Sales"] - t["Actual Sales"]
    return t.head(n).round(2)


# ---------------------------------------------------------------- models
def run_simple(df, feature="Quantity", test_size=0.2):
    X, y = df[[feature]].astype(float), df[REG_TARGET]
    Xtr, Xte, ytr, yte = _split(X, y, test_size)
    model = LinearRegression().fit(Xtr, ytr)
    pred = model.predict(Xte)
    return {"name": "Simple Linear Regression", "type": "regression", "model": model, "features": [feature],
            "metrics": regression_metrics(yte, pred), "y_test": yte, "y_pred": pred, "X_test": Xte,
            "predictions": _prediction_table(yte, pred),
            "equation": f"Sales = {model.intercept_:.2f} + ({model.coef_[0]:.2f} x {feature})",
            "n_train": len(Xtr), "n_test": len(Xte)}


def run_multiple(df, numeric_features=None, category_features=None, test_size=0.2):
    numeric_features = MODEL_NUMERIC_FEATURES if numeric_features is None else list(numeric_features)
    category_features = MODEL_CATEGORY_FEATURES if category_features is None else list(category_features)
    X = build_feature_matrix(df, numeric_features, category_features)
    y = df[REG_TARGET]
    Xtr, Xte, ytr, yte = _split(X, y, test_size)
    model = LinearRegression().fit(Xtr, ytr)
    pred = model.predict(Xte)
    coefs = (pd.DataFrame({"Feature": X.columns, "Coefficient": model.coef_})
             .sort_values("Coefficient", key=abs, ascending=False).round(3).reset_index(drop=True))
    return {"name": "Multiple Linear Regression", "type": "regression", "model": model,
            "features": numeric_features + category_features, "metrics": regression_metrics(yte, pred),
            "y_test": yte, "y_pred": pred, "predictions": _prediction_table(yte, pred),
            "coefficients": coefs, "intercept": float(model.intercept_), "n_train": len(Xtr), "n_test": len(Xte)}


def run_polynomial(df, feature="Quantity", degree=2, test_size=0.2):
    X, y = df[[feature]].astype(float), df[REG_TARGET]
    Xtr, Xte, ytr, yte = _split(X, y, test_size)
    model = make_pipeline(PolynomialFeatures(degree=degree, include_bias=False), LinearRegression()).fit(Xtr, ytr)
    pred = model.predict(Xte)
    return {"name": f"Polynomial Regression (degree {degree})", "type": "regression", "model": model,
            "features": [feature], "degree": degree, "metrics": regression_metrics(yte, pred),
            "y_test": yte, "y_pred": pred, "X_test": Xte, "X_train": Xtr, "y_train": ytr,
            "predictions": _prediction_table(yte, pred), "n_train": len(Xtr), "n_test": len(Xte)}


def run_logistic(df, numeric_features=None, category_features=None, test_size=0.2, threshold=None):
    """Classify each order line as High Sales (1) or Low Sales (0)."""
    numeric_features = MODEL_NUMERIC_FEATURES if numeric_features is None else list(numeric_features)
    category_features = MODEL_CATEGORY_FEATURES if category_features is None else list(category_features)
    d, thr = add_sales_class(df, threshold)
    X = build_feature_matrix(d, numeric_features, category_features)
    y = d["High_Sales"]
    if y.nunique() < 2:
        raise ValueError("Only one class found - choose a different sales threshold.")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
    pred = model.predict(Xte)
    prob = model.predict_proba(Xte)[:, 1]
    metrics = {
        "Accuracy": float(accuracy_score(yte, pred)),
        "Precision": float(precision_score(yte, pred, zero_division=0)),
        "Recall": float(recall_score(yte, pred, zero_division=0)),
    }
    table = pd.DataFrame({"Actual": np.where(np.asarray(yte) == 1, "High Sales", "Low Sales"),
                          "Predicted": np.where(pred == 1, "High Sales", "Low Sales"),
                          "P(High Sales)": prob.round(3)}).head(10)
    return {"name": "Logistic Regression", "type": "classification", "model": model, "threshold": thr,
            "features": numeric_features + category_features, "metrics": metrics,
            "confusion": confusion_matrix(yte, pred, labels=[0, 1]), "predictions": table,
            "y_test": yte, "y_pred": pred, "n_train": len(Xtr), "n_test": len(Xte)}


def compare_models(df, feature="Quantity", degree=2, test_size=0.2):
    """Run the three regression models and return (comparison_table, results_dict)."""
    results = {"simple": run_simple(df, feature, test_size=test_size),
               "multiple": run_multiple(df, test_size=test_size),
               "polynomial": run_polynomial(df, feature, degree, test_size)}
    rows = [{"Model": r["name"], **{k: round(v, 4) for k, v in r["metrics"].items()}} for r in results.values()]
    return pd.DataFrame(rows), results


# ------------------------------------------------------ monthly forecast
def forecast_monthly_sales(df, months_ahead=6):
    """
    FORECAST: fit a straight line to monthly sales against the month number and extend it.
    Returns (history_df, forecast_df, r2). Simple and easy to explain in a viva.
    """
    monthly = (df.groupby("Order YearMonth", as_index=False)["Sales"].sum().sort_values("Order YearMonth"))
    monthly["t"] = np.arange(len(monthly))
    model = LinearRegression().fit(monthly[["t"]], monthly["Sales"])
    r2 = float(model.score(monthly[["t"]], monthly["Sales"]))
    last = pd.Period(monthly["Order YearMonth"].iloc[-1], freq="M")
    future_t = np.arange(len(monthly), len(monthly) + months_ahead)
    fc = pd.DataFrame({"Order YearMonth": [str(last + i) for i in range(1, months_ahead + 1)],
                       "Forecast Sales": model.predict(pd.DataFrame({"t": future_t})).clip(min=0)})
    return monthly, fc, r2


# ----------------------------------------------------------------- plots
def plot_actual_vs_predicted(result):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.scatter(result["y_test"], result["y_pred"], alpha=0.35, s=14, color="#1f7a8c")
    lo, hi = float(np.min(result["y_test"])), float(np.max(result["y_test"]))
    ax.plot([lo, hi], [lo, hi], "r--", label="Perfect prediction")
    ax.set_xlabel("Actual Sales")
    ax.set_ylabel("Predicted Sales")
    ax.set_title(result["name"] + ": Actual vs Predicted")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_fit_line(df, simple, poly):
    """Scatter of the single feature vs Sales with the straight line and the polynomial curve."""
    feature = simple["features"][0]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    s = df.sample(min(len(df), 2500), random_state=1)
    ax.scatter(s[feature], s[REG_TARGET], alpha=0.25, s=10, color="gray", label="Data")
    xs = pd.DataFrame({feature: np.linspace(df[feature].min(), df[feature].max(), 200)})
    ax.plot(xs[feature], simple["model"].predict(xs), color="#d1495b", linewidth=2, label="Simple (straight line)")
    ax.plot(xs[feature], poly["model"].predict(xs), color="#2a9d8f", linewidth=2, label=poly["name"])
    ax.set_xlabel(feature)
    ax.set_ylabel("Sales (capped)")
    ax.set_title("Straight line vs polynomial curve")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_confusion(cm, title="Logistic Regression - Confusion Matrix"):
    import seaborn as sns
    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Low Sales", "High Sales"], yticklabels=["Low Sales", "High Sales"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_forecast(history, forecast):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(history["Order YearMonth"], history["Sales"], marker="o", color="#1f7a8c", label="Actual monthly sales")
    ax.plot(forecast["Order YearMonth"], forecast["Forecast Sales"], marker="o", linestyle="--", color="#e07a5f",
            label="Forecast")
    labels = list(history["Order YearMonth"]) + list(forecast["Order YearMonth"])
    step = max(1, len(labels) // 14)
    ax.set_xticks(range(0, len(labels), step))
    ax.set_xticklabels(labels[::step], rotation=45, ha="right")
    ax.set_title("Monthly Sales Forecast (linear trend)")
    ax.legend()
    fig.tight_layout()
    return fig


def main():
    from modules.data_loader import load_clean_data

    df, _, source, is_sample = load_clean_data()
    print("Data source:", source, "(SYNTHETIC - numbers below are NOT real results)" if is_sample else "")
    table, res = compare_models(df)
    print("\nREGRESSION MODEL COMPARISON (target: Sales, capped)")
    print(table.to_string(index=False))
    print("\nSimple equation:", res["simple"]["equation"])
    print("\nSample predictions (multiple regression):")
    print(res["multiple"]["predictions"].to_string(index=False))
    lg = run_logistic(df)
    print(f"\nLOGISTIC REGRESSION (High Sales = Sales > {lg['threshold']:.2f}, the median)")
    for k, v in lg["metrics"].items():
        print(f"  {k}: {v:.4f}")
    print("  Confusion matrix [[TN FP],[FN TP]]:\n", lg["confusion"])
    h, f, r2 = forecast_monthly_sales(df)
    print(f"\nForecast next months (trend R2={r2:.3f}):\n", f.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
