"""
modules/sample_data.py
Creates a SYNTHETIC (made-up) Superstore-style CSV so you can test the
project before downloading the real dataset.

IMPORTANT: every number produced from this file is fake. Never present
results from it as real business findings. The real dataset must be used
for your final demonstration.

The file deliberately contains a few blank cells and duplicate rows so the
Data Wrangling practical has something to clean. (The real Superstore file
is almost perfectly clean.)

Run directly:   python modules/sample_data.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from modules.utils import SAMPLE_CSV

# sub-category -> (category, typical unit price, typical profit margin)
SUB_CATEGORIES = {
    "Chairs": ("Furniture", 180, 0.12), "Tables": ("Furniture", 300, -0.02),
    "Bookcases": ("Furniture", 220, 0.08), "Furnishings": ("Furniture", 40, 0.15),
    "Binders": ("Office Supplies", 14, 0.28), "Paper": ("Office Supplies", 12, 0.40),
    "Labels": ("Office Supplies", 8, 0.42), "Storage": ("Office Supplies", 60, 0.10),
    "Art": ("Office Supplies", 9, 0.25), "Appliances": ("Office Supplies", 90, 0.18),
    "Phones": ("Technology", 220, 0.14), "Accessories": ("Technology", 45, 0.22),
    "Machines": ("Technology", 400, 0.05), "Copiers": ("Technology", 900, 0.30),
}
PREFIX = {"Furniture": "FUR", "Office Supplies": "OFF", "Technology": "TEC"}

# region -> list of (country, state, city)
LOCATIONS = {
    "West": [("United States", "California", "Los Angeles"), ("United States", "California", "San Francisco"),
             ("United States", "Washington", "Seattle")],
    "East": [("United States", "New York", "New York City"), ("United States", "Pennsylvania", "Philadelphia")],
    "Central": [("United States", "Illinois", "Chicago"), ("United States", "Texas", "Houston")],
    "South": [("United States", "Florida", "Miami"), ("United States", "Georgia", "Atlanta")],
}

# Products that are deliberately bought together (gives Apriori something to find)
BUNDLES = [("Chairs", "Tables"), ("Phones", "Accessories"), ("Binders", "Paper"),
           ("Labels", "Binders"), ("Storage", "Art"), ("Machines", "Accessories")]


def generate_sample_csv(path=SAMPLE_CSV, n_orders=1600, seed=42) -> Path:
    rng = np.random.default_rng(seed)

    # ---- products: 5 per sub-category
    products = []
    for sub, (cat, price, margin) in SUB_CATEGORIES.items():
        for k in range(1, 6):
            products.append({
                "Product ID": f"{PREFIX[cat]}-{sub[:2].upper()}-{10000000 + len(products)}",
                "Category": cat, "Sub-Category": sub,
                "Product Name": f"Sample {sub} Model {k}",
                "price": price * rng.uniform(0.6, 1.5), "margin": margin,
            })
    prod_df = pd.DataFrame(products)

    # ---- customers
    segments = ["Consumer", "Corporate", "Home Office"]
    customers = [(f"SC-{i:04d}", f"Sample Customer {i:03d}", rng.choice(segments, p=[0.52, 0.30, 0.18]))
                 for i in range(1, 281)]

    ship_modes = {"Same Day": (0, 1), "First Class": (1, 4), "Second Class": (3, 6), "Standard Class": (4, 8)}
    ship_names = list(ship_modes)
    ship_probs = [0.05, 0.15, 0.20, 0.60]

    # order dates: more orders in later years and in Q4
    all_days = pd.date_range("2014-01-01", "2017-12-30")
    weights = np.array([(1 + 0.25 * (d.year - 2014)) * (1.6 if d.month in (9, 10, 11, 12) else 1.0)
                        for d in all_days])
    weights = weights / weights.sum()

    rows, row_id = [], 1
    for o in range(1, n_orders + 1):
        order_date = all_days[rng.choice(len(all_days), p=weights)]
        cust = customers[rng.integers(len(customers))]
        region = rng.choice(list(LOCATIONS))
        country, state, city = LOCATIONS[region][rng.integers(len(LOCATIONS[region]))]
        mode = rng.choice(ship_names, p=ship_probs)
        ship_date = order_date + pd.Timedelta(days=int(rng.integers(*ship_modes[mode])))
        order_id = f"US-{order_date.year}-{100000 + o}"

        # choose the products in this basket
        chosen = []
        if rng.random() < 0.40:                              # a "bundle" order
            a, b = BUNDLES[rng.integers(len(BUNDLES))]
            chosen.append(prod_df[prod_df["Sub-Category"] == a].sample(1, random_state=int(rng.integers(1e9))).iloc[0])
            chosen.append(prod_df[prod_df["Sub-Category"] == b].sample(1, random_state=int(rng.integers(1e9))).iloc[0])
        extra = int(rng.choice([0, 1, 2, 3], p=[0.45, 0.30, 0.17, 0.08]))
        for _ in range(extra):
            chosen.append(prod_df.iloc[rng.integers(len(prod_df))])
        if not chosen:
            chosen.append(prod_df.iloc[rng.integers(len(prod_df))])
        seen = set()
        for p in chosen:
            if p["Product ID"] in seen:
                continue
            seen.add(p["Product ID"])
            qty = int(rng.choice([1, 2, 3, 4, 5, 6, 7, 8], p=[0.20, 0.25, 0.20, 0.13, 0.10, 0.06, 0.04, 0.02]))
            disc = float(rng.choice([0, 0.1, 0.2, 0.3, 0.4, 0.5], p=[0.45, 0.10, 0.25, 0.08, 0.07, 0.05]))
            sales = p["price"] * qty * (1 - disc) * rng.uniform(0.9, 1.1)
            profit = sales * (p["margin"] - 0.9 * disc) + rng.normal(0, 0.02 * sales)
            rows.append({
                "Row ID": row_id, "Order ID": order_id,
                "Order Date": order_date.strftime("%m/%d/%Y"), "Ship Date": ship_date.strftime("%m/%d/%Y"),
                "Ship Mode": mode, "Customer ID": cust[0], "Customer Name": cust[1], "Segment": cust[2],
                "Country": country, "City": city, "State": state, "Region": region,
                "Product ID": p["Product ID"], "Category": p["Category"], "Sub-Category": p["Sub-Category"],
                "Product Name": p["Product Name"],
                "Sales": round(sales, 2), "Quantity": qty, "Discount": disc, "Profit": round(profit, 2),
            })
            row_id += 1

    df = pd.DataFrame(rows)

    # ---- deliberate "dirt" for the wrangling demo
    blank_profit = rng.choice(df.index, 12, replace=False)
    blank_city = rng.choice(df.index, 6, replace=False)
    df.loc[blank_profit, "Profit"] = np.nan
    df.loc[blank_city, "City"] = np.nan
    dupes = df.sample(10, random_state=1).copy()
    dupes["Row ID"] = range(row_id, row_id + len(dupes))     # same data, new Row ID
    df = pd.concat([df, dupes], ignore_index=True)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    out = generate_sample_csv()
    print(f"Synthetic sample written to: {out}")
    print("REMINDER: this data is made up - use the real Superstore CSV for your final results.")
