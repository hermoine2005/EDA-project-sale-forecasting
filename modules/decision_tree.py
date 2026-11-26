"""
modules/decision_tree.py  -  PRACTICAL 6: Decision Tree Classification (High Sales / Low Sales)

Run on its own:   python modules/decision_tree.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from modules.utils import add_sales_class, build_feature_matrix

RANDOM_STATE = 42
TREE_NUMERIC = ["Quantity", "Discount", "Order Month"]
TREE_CATEGORY = ["Category", "Sub-Category", "Region", "Segment", "Ship Mode"]

THEORY = {
    "Entropy": "Entropy measures DISORDER (impurity) of a node: H = -sum(p_i * log2(p_i)). "
               "0 = perfectly pure (all one class); 1 = a 50/50 mix of two classes.",
    "Information Gain": "Information Gain = Entropy(parent) - weighted average Entropy(children). The tree picks the split "
                        "with the HIGHEST gain, i.e. the split that removes the most disorder.",
    "Gini Index": "Gini = 1 - sum(p_i^2). 0 = pure; 0.5 = 50/50 mix of two classes. Same idea as entropy but cheaper "
                  "to compute (no logarithm). scikit-learn's default.",
    "Entropy vs Gini": "Both usually give very similar trees. Gini is slightly faster; entropy (information gain) is "
                       "the textbook ID3/C4.5 measure.",
}


def entropy(y) -> float:
    p = pd.Series(y).value_counts(normalize=True).to_numpy()
    return float(-(p * np.log2(p)).sum())


def gini(y) -> float:
    p = pd.Series(y).value_counts(normalize=True).to_numpy()
    return float(1 - (p ** 2).sum())


def impurity_demo(df: pd.DataFrame, split_column="Category") -> dict:
    """
    Worked example built from YOUR data: entropy & gini of the whole dataset, and the
    information gain of splitting on one column (default Category).
    """
    d, thr = add_sales_class(df)
    parent_h, parent_g = entropy(d["High_Sales"]), gini(d["High_Sales"])
    rows, w_h, w_g = [], 0.0, 0.0
    for value, part in d.groupby(split_column):
        w = len(part) / len(d)
        h, g = entropy(part["High_Sales"]), gini(part["High_Sales"])
        w_h += w * h
        w_g += w * g
        rows.append({split_column: value, "Rows": len(part), "Weight": round(w, 3),
                     "Entropy": round(h, 4), "Gini": round(g, 4)})
    return {"threshold": thr, "parent_entropy": parent_h, "parent_gini": parent_g,
            "info_gain": parent_h - w_h, "gini_gain": parent_g - w_g,
            "table": pd.DataFrame(rows), "split_column": split_column}


def train_tree(df, criterion="gini", max_depth=4, min_samples_leaf=20, test_size=0.2):
    """Train and evaluate a decision tree. criterion = 'gini' or 'entropy'."""
    if criterion not in ("gini", "entropy"):
        raise ValueError("criterion must be 'gini' or 'entropy'")
    d, thr = add_sales_class(df)
    X = build_feature_matrix(d, TREE_NUMERIC, TREE_CATEGORY)
    y = d["High_Sales"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y)
    model = DecisionTreeClassifier(criterion=criterion, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                   random_state=RANDOM_STATE).fit(Xtr, ytr)
    pred = model.predict(Xte)
    metrics = {
        "Accuracy": float(accuracy_score(yte, pred)),
        "Precision": float(precision_score(yte, pred, zero_division=0)),
        "Recall": float(recall_score(yte, pred, zero_division=0)),
        "F1-score": float(f1_score(yte, pred, zero_division=0)),
    }
    importance = (pd.DataFrame({"Feature": X.columns, "Importance": model.feature_importances_})
                  .query("Importance > 0").sort_values("Importance", ascending=False).round(4).reset_index(drop=True))
    predictions = pd.DataFrame({"Actual": np.where(np.asarray(yte) == 1, "High Sales", "Low Sales"),
                                "Predicted": np.where(pred == 1, "High Sales", "Low Sales")}).head(10)
    return {"model": model, "feature_names": list(X.columns), "criterion": criterion, "max_depth": max_depth,
            "threshold": thr, "metrics": metrics, "confusion": confusion_matrix(yte, pred, labels=[0, 1]),
            "train_accuracy": float(accuracy_score(ytr, model.predict(Xtr))), "importance": importance,
            "predictions": predictions, "rules_text": export_text(model, feature_names=list(X.columns)),
            "n_train": len(Xtr), "n_test": len(Xte)}


def plot_decision_tree(result, max_plot_depth=3):
    """Draw the tree. Only the top levels are drawn so that the text stays readable."""
    depth = min(result["max_depth"], max_plot_depth)
    fig, ax = plt.subplots(figsize=(22, 9))
    plot_tree(result["model"], feature_names=result["feature_names"], class_names=["Low Sales", "High Sales"],
              filled=True, rounded=True, fontsize=9, max_depth=depth, ax=ax, proportion=False, impurity=True)
    ax.set_title(f"Decision Tree ({result['criterion']}) - top {depth} levels shown")
    fig.tight_layout()
    return fig


def plot_confusion(cm, criterion):
    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", cbar=False, ax=ax,
                xticklabels=["Low Sales", "High Sales"], yticklabels=["Low Sales", "High Sales"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix ({criterion})")
    fig.tight_layout()
    return fig


def plot_importance(importance, top=10):
    data = importance.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.barh(data["Feature"], data["Importance"], color="#1f7a8c")
    ax.set_title("Feature importance")
    fig.tight_layout()
    return fig


def main():
    from modules.data_loader import load_clean_data

    df, _, source, is_sample = load_clean_data()
    print("Data source:", source, "(SYNTHETIC - numbers below are NOT real results)" if is_sample else "")
    demo = impurity_demo(df)
    print(f"\nHigh Sales means Sales > {demo['threshold']:.2f} (median)")
    print(f"Entropy(parent)={demo['parent_entropy']:.4f}  Gini(parent)={demo['parent_gini']:.4f}")
    print(demo["table"].to_string(index=False))
    print(f"Information gain (split on {demo['split_column']}) = {demo['info_gain']:.4f}")
    for crit in ("gini", "entropy"):
        r = train_tree(df, crit)
        print(f"\n== {crit.upper()} tree ==  test metrics:", {k: round(v, 4) for k, v in r["metrics"].items()})
        print("Confusion matrix [[TN FP],[FN TP]]:\n", r["confusion"])
    print("\nTree rules (entropy):\n", r["rules_text"][:900])


if __name__ == "__main__":
    main()
