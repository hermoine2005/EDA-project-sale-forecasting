"""
tests/test_modules.py  -  quick self-check of the six practicals (no Streamlit / PostgreSQL needed).
Run:   python tests/test_modules.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from modules import (association, data_warehouse as dwh, decision_tree, gain_analysis, hypothesis_tests as ht,
                     olap_analysis as olap, regression)
from modules.data_loader import load_clean_data

df, report, source, is_sample = load_clean_data()
print(f"Testing with: {source}")
checks = []


def check(name, condition):
    checks.append(condition)
    print(("PASS  " if condition else "FAIL  ") + name)


# Practical 3
check("no missing values after cleaning", int(df[["Sales", "Profit", "Quantity", "Discount"]].isna().sum().sum()) == 0)
check("no duplicate rows after cleaning", int(df.drop(columns=["Row ID"], errors="ignore").duplicated().sum()) == 0)

# Practical 1
star = dwh.build_star_schema(df)
snow = dwh.build_snowflake_schema(star)
check("fact_sales has one row per cleaned row", len(star["fact_sales"]) == len(df))
check("fact sales total equals dataset total", np.isclose(star["fact_sales"]["sales"].sum(), df["Sales"].sum(), rtol=1e-6))
check("snowflake city table matches region dimension", len(snow["snow_dim_city"]) == len(star["dim_region"]))

# Practical 2
mart = olap.make_mart(df)
roll = olap.rollup(mart)
check("roll-up grand total equals total sales", np.isclose(roll.iloc[-1]["total_sales"], df["Sales"].sum(), atol=1))
check("data cube has 8 grouping levels", set(olap.data_cube(mart)["grouping_id"]) == set(range(8)))

# Practical 4
table, _ = regression.compare_models(df)
check("regression comparison has 3 models", len(table) == 3)
lg = regression.run_logistic(df)
check("logistic regression accuracy is a probability", 0 <= lg["metrics"]["Accuracy"] <= 1)

# Practical 5
res = association.run_apriori(df, "Sub-Category", min_support=0.01, min_confidence=0.2)
check("apriori finds frequent itemsets", len(res["frequent_itemsets"]) > 0)
if not res["rules"].empty:
    check("rule metrics are valid (lift > 0, confidence <= 1)",
          bool((res["rules"]["lift"] > 0).all() and (res["rules"]["confidence"] <= 1.0001).all()))

# Practical 6
for crit in ("gini", "entropy"):
    r = decision_tree.train_tree(df, crit)
    check(f"decision tree ({crit}) accuracy is a probability", 0 <= r["metrics"]["Accuracy"] <= 1)

# Practical 7
demo = ht.run_all_demo(df)
check("all 9 hypothesis tests ran", len(demo) == 9)
check("every p-value is between 0 and 1", all(0 <= r["p_value"] <= 1 for r in demo.values()))

# Practical 8
gtable, _ = gain_analysis.rank_attributes(df)
check("gain ratio and information gain are valid (non-negative) for every attribute",
      bool((gtable["Gain Ratio"] >= 0).all() and (gtable["Information Gain"] >= -1e-9).all()))

print(f"\n{sum(checks)} of {len(checks)} checks passed.")
sys.exit(0 if all(checks) else 1)
