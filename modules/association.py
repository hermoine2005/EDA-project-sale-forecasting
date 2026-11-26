"""
modules/association.py  -  PRACTICAL 5: Market Basket Analysis (Apriori) with MLxtend

Transactions = Order ID (the basket) + Product Name (the items).
Support, Confidence and Lift are calculated by MLxtend.

Run on its own:   python modules/association.py
"""
import inspect
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

try:
    from mlxtend.frequent_patterns import apriori, association_rules
    from mlxtend.preprocessing import TransactionEncoder
    HAS_MLXTEND = True
except ImportError:          # the project still runs with a small built-in Apriori
    HAS_MLXTEND = False

ITEM_LEVELS = {"Product Name": "Product Name", "Sub-Category": "Sub-Category", "Category": "Category"}

THEORY = {
    "Support": "Support(A) = orders containing A / total orders. How POPULAR the itemset is.",
    "Confidence": "Confidence(A -> B) = Support(A and B) / Support(A). If a customer buys A, how OFTEN do they also buy B?",
    "Lift": "Lift(A -> B) = Confidence(A -> B) / Support(B). Lift > 1: A and B are bought together MORE than by chance; "
            "= 1: independent; < 1: bought together less than chance.",
    "Apriori": "Apriori finds frequent itemsets level by level (1 item, 2 items, ...). Key rule: if an itemset is "
               "infrequent, every bigger itemset containing it is infrequent too, so those are never counted (pruning).",
}


def prepare_transactions(df: pd.DataFrame, item_column="Product Name") -> list:
    """One list of items per Order ID (duplicates inside an order removed)."""
    baskets = df.groupby("Order ID")[item_column].apply(lambda s: sorted(set(s.astype(str))))
    return baskets.tolist()


def to_basket_matrix(transactions: list) -> pd.DataFrame:
    """Rows = orders, columns = items, values = True/False (the 'basket format')."""
    if HAS_MLXTEND:
        te = TransactionEncoder()
        arr = te.fit(transactions).transform(transactions, sparse=False) if "sparse" in inspect.signature(
            te.transform).parameters else te.fit(transactions).transform(transactions)
        return pd.DataFrame(arr, columns=te.columns_)
    items = sorted({i for t in transactions for i in t})
    return pd.DataFrame([[i in set(t) for i in items] for t in transactions], columns=items)


# ------------------------------------------------ fallback (no mlxtend)
def _fallback_apriori(basket: pd.DataFrame, min_support: float, max_len: int):
    n = len(basket)
    cols = list(basket.columns)
    data = basket.to_numpy()
    sup1 = data.mean(axis=0)
    frequent = {frozenset([cols[i]]): float(sup1[i]) for i in range(len(cols)) if sup1[i] >= min_support}
    all_freq, current, k = dict(frequent), list(frequent), 1
    while current and k < max_len:
        k += 1
        items = sorted({i for s in current for i in s})
        nxt = {}
        for cand in itertools.combinations(items, k):
            cs = frozenset(cand)
            if all(frozenset(sub) in all_freq for sub in itertools.combinations(cand, k - 1)):   # pruning
                idx = [cols.index(c) for c in cand]
                sup = float(data[:, idx].all(axis=1).sum() / n)
                if sup >= min_support:
                    nxt[cs] = sup
        all_freq.update(nxt)
        current = list(nxt)
    return pd.DataFrame({"support": list(all_freq.values()), "itemsets": list(all_freq.keys())})


def _fallback_rules(freq: pd.DataFrame, min_conf: float):
    sup = dict(zip(freq["itemsets"], freq["support"]))
    rows = []
    for itemset, s in sup.items():
        if len(itemset) < 2:
            continue
        for r in range(1, len(itemset)):
            for ante in map(frozenset, itertools.combinations(itemset, r)):
                cons = itemset - ante
                conf = s / sup[ante]
                if conf >= min_conf:
                    rows.append({"antecedents": ante, "consequents": cons, "antecedent support": sup[ante],
                                 "consequent support": sup[cons], "support": s, "confidence": conf,
                                 "lift": conf / sup[cons]})
    return pd.DataFrame(rows)


# -------------------------------------------------------------- main API
def run_apriori(df, item_column="Product Name", min_support=0.01, min_confidence=0.3, max_len=3):
    """
    Returns a dict with: transactions, basket, frequent_itemsets, rules, n_orders, engine.
    Raises ValueError with a friendly message if no itemsets are found.
    """
    if item_column not in df.columns:
        raise ValueError(f"Column '{item_column}' not found in the data.")
    transactions = prepare_transactions(df, item_column)
    n_orders = len(transactions)
    basket = to_basket_matrix(transactions)

    # Safety: thousands of frequent single items would make Apriori use huge amounts of memory/time
    n_frequent_items = int((basket.mean(axis=0) >= min_support).sum())
    if max_len >= 2 and n_frequent_items > 800:
        raise ValueError(f"{n_frequent_items:,} single items reach this support, which is too many to combine on a "
                         f"normal laptop. Increase the minimum support, or choose Sub-Category / Category items.")

    if HAS_MLXTEND:
        freq = apriori(basket, min_support=min_support, use_colnames=True, max_len=max_len,
                       low_memory=(n_frequent_items > 300))
    else:
        freq = _fallback_apriori(basket, min_support, max_len)
    if freq.empty:
        raise ValueError(f"No frequent itemsets at min_support={min_support}. "
                         f"Lower the minimum support (the dataset has {n_orders:,} orders and {basket.shape[1]:,} "
                         f"distinct items; with so many products, support values are naturally small).")
    freq = freq.sort_values("support", ascending=False).reset_index(drop=True)
    freq["length"] = freq["itemsets"].apply(len)
    freq["itemset"] = freq["itemsets"].apply(lambda s: " + ".join(sorted(s)))

    rules = pd.DataFrame()
    if (freq["length"] >= 2).any():
        if HAS_MLXTEND:
            kwargs = {"metric": "confidence", "min_threshold": min_confidence}
            if "num_itemsets" in inspect.signature(association_rules).parameters:   # newer MLxtend versions
                kwargs["num_itemsets"] = n_orders
            rules = association_rules(freq[["support", "itemsets"]], **kwargs)
        else:
            rules = _fallback_rules(freq, min_confidence)
    if not rules.empty:
        rules["antecedent"] = rules["antecedents"].apply(lambda s: ", ".join(sorted(s)))
        rules["consequent"] = rules["consequents"].apply(lambda s: ", ".join(sorted(s)))
        rules = rules.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)
    return {"transactions": transactions, "basket": basket, "frequent_itemsets": freq, "rules": rules,
            "n_orders": n_orders, "engine": "MLxtend" if HAS_MLXTEND else "built-in fallback (install mlxtend)"}


def rules_for_display(rules: pd.DataFrame, top=20) -> pd.DataFrame:
    if rules.empty:
        return rules
    out = rules[["antecedent", "consequent", "support", "confidence", "lift"]].head(top).copy()
    out.columns = ["If customer buys", "They also buy", "Support", "Confidence", "Lift"]
    return out.round(4)


def plot_top_itemsets(freq, top=10):
    multi = freq[freq["length"] >= 2].head(top)
    data = multi if not multi.empty else freq.head(top)
    data = data.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(data["itemset"].str.slice(0, 70), data["support"], color="#1f7a8c")
    ax.set_xlabel("Support")
    ax.set_title("Top frequent itemsets" + (" (2+ items)" if not multi.empty else ""))
    fig.tight_layout()
    return fig


def plot_rules_scatter(rules):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    sc = ax.scatter(rules["support"], rules["confidence"], c=rules["lift"], cmap="viridis", s=45, alpha=0.8)
    fig.colorbar(sc, label="Lift")
    ax.set_xlabel("Support")
    ax.set_ylabel("Confidence")
    ax.set_title("Association rules (colour = lift)")
    fig.tight_layout()
    return fig


def main():
    from modules.data_loader import load_clean_data

    df, _, source, is_sample = load_clean_data()
    print("Data source:", source, "(SYNTHETIC)" if is_sample else "", "| engine:", "MLxtend" if HAS_MLXTEND else "fallback")
    level, support = ("Product Name", 0.01) if df["Product Name"].nunique() < 300 else ("Sub-Category", 0.01)
    res = run_apriori(df, level, min_support=support, min_confidence=0.3)
    print(f"Items = {level}; orders = {res['n_orders']:,}; frequent itemsets = {len(res['frequent_itemsets'])}; "
          f"rules = {len(res['rules'])}")
    print(res["frequent_itemsets"][["itemset", "support"]].head(8).round(4).to_string(index=False))
    print(rules_for_display(res["rules"], 10).to_string(index=False))


if __name__ == "__main__":
    main()
