"""
run_all.py  -  run all practicals in the terminal (no Streamlit needed).
    python run_all.py
Also saves outputs/cleaned_data.csv and the charts in outputs/charts/.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from modules import (association, data_warehouse, data_wrangling, decision_tree, gain_analysis,
                     hypothesis_tests, olap_analysis, regression)

STEPS = [("PRACTICAL 1 - DATA WAREHOUSE", data_warehouse.main),
         ("PRACTICAL 2 - OLAP ANALYSIS", olap_analysis.main),
         ("PRACTICAL 3 - DATA WRANGLING", data_wrangling.main),
         ("PRACTICAL 4 - REGRESSION", regression.main),
         ("PRACTICAL 5 - ASSOCIATION (APRIORI)", association.main),
         ("PRACTICAL 6 - DECISION TREE", decision_tree.main),
         ("PRACTICAL 7 - HYPOTHESIS TESTS (Z, T, F, CHI-SQUARE)", hypothesis_tests.main),
         ("PRACTICAL 8 - GAIN RATIO AND GINI INDEX", gain_analysis.main)]

if __name__ == "__main__":
    failed = []
    for title, func in STEPS:
        print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)
        try:
            func()
        except Exception as e:                                           # noqa: BLE001
            failed.append(title)
            print(f"ERROR in {title}: {e}")
    print("\n" + ("All practicals finished." if not failed else f"Problems in: {', '.join(failed)}"))
