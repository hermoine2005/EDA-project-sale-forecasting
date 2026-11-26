"""
modules/data_warehouse.py  -  PRACTICAL 1: Design Data Warehouse

Builds the dimension and fact tables (Star Schema) as pandas DataFrames from
the cleaned data, plus the Snowflake and Star-Constellation variants.
The SAME frames are loaded into PostgreSQL by database/load_warehouse.py,
and are used directly in "CSV mode" when PostgreSQL is not available.

Run on its own:   python modules/data_warehouse.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd


# =====================================================================
# 1. STAR SCHEMA  (Fact_Sales + 4 dimensions)
# =====================================================================
def build_dim_time(df: pd.DataFrame) -> pd.DataFrame:
    """One row per calendar date that appears as an order date OR a ship date."""
    dates = pd.Series(pd.concat([df["Order Date"], df["Ship Date"]]).dt.normalize().unique())
    dates = dates.sort_values().reset_index(drop=True)
    return pd.DataFrame({
        "time_key": dates.dt.strftime("%Y%m%d").astype(int),       # e.g. 20161108
        "full_date": dates.dt.date,
        "day_of_month": dates.dt.day,
        "month": dates.dt.month,
        "month_name": dates.dt.month_name(),
        "quarter": dates.dt.quarter,
        "year": dates.dt.year,
        "day_name": dates.dt.day_name(),
        "is_weekend": dates.dt.dayofweek >= 5,
    })


def build_dim_customer(df: pd.DataFrame) -> pd.DataFrame:
    dim = (df[["Customer ID", "Customer Name", "Segment"]].drop_duplicates()
           .sort_values("Customer ID").reset_index(drop=True))
    dim.insert(0, "customer_key", range(1, len(dim) + 1))          # surrogate key
    return dim.rename(columns={"Customer ID": "customer_id", "Customer Name": "customer_name",
                               "Segment": "segment"})


def build_dim_product(df: pd.DataFrame) -> pd.DataFrame:
    dim = (df[["Product ID", "Product Name", "Category", "Sub-Category"]].drop_duplicates()
           .sort_values(["Category", "Sub-Category", "Product Name", "Product ID"]).reset_index(drop=True))
    dim.insert(0, "product_key", range(1, len(dim) + 1))
    return dim.rename(columns={"Product ID": "product_id", "Product Name": "product_name",
                               "Category": "category", "Sub-Category": "sub_category"})


def build_dim_region(df: pd.DataFrame) -> pd.DataFrame:
    dim = (df[["Country", "Region", "State", "City"]].drop_duplicates()
           .sort_values(["Country", "Region", "State", "City"]).reset_index(drop=True))
    dim.insert(0, "region_key", range(1, len(dim) + 1))
    return dim.rename(columns={"Country": "country", "Region": "region", "State": "state", "City": "city"})


def build_fact_sales(df, dim_customer, dim_product, dim_region) -> pd.DataFrame:
    """
    GRAIN: one row per order line item (one product on one order).
    Foreign keys are found by joining the cleaned data to each dimension.
    """
    f = df.copy()
    f = f.merge(dim_customer.rename(columns={"customer_id": "Customer ID", "customer_name": "Customer Name",
                                             "segment": "Segment"}),
                on=["Customer ID", "Customer Name", "Segment"], how="left")
    f = f.merge(dim_product.rename(columns={"product_id": "Product ID", "product_name": "Product Name",
                                            "category": "Category", "sub_category": "Sub-Category"}),
                on=["Product ID", "Product Name", "Category", "Sub-Category"], how="left")
    f = f.merge(dim_region.rename(columns={"country": "Country", "region": "Region", "state": "State",
                                           "city": "City"}),
                on=["Country", "Region", "State", "City"], how="left")
    if len(f) != len(df) or f[["customer_key", "product_key", "region_key"]].isna().any().any():
        raise ValueError("Fact table build failed: a row could not be matched to a dimension "
                         "(duplicate or missing dimension rows). Check the dataset for inconsistent names.")
    fact = pd.DataFrame({
        "row_id": f["Row ID"].astype("Int64") if "Row ID" in f.columns else range(1, len(f) + 1),
        "order_id": f["Order ID"].astype(str),
        "order_date_key": f["Order Date"].dt.strftime("%Y%m%d").astype(int),
        "ship_date_key": f["Ship Date"].dt.strftime("%Y%m%d").astype(int),
        "customer_key": f["customer_key"].astype(int),
        "product_key": f["product_key"].astype(int),
        "region_key": f["region_key"].astype(int),
        "ship_mode": f["Ship Mode"].astype(str),
        "sales": f["Sales"].round(4),
        "quantity": f["Quantity"].astype(int),
        "discount": f["Discount"].round(2),
        "profit": f["Profit"].round(4),
    })
    return fact


def build_star_schema(df: pd.DataFrame) -> dict:
    """Return {table_name: DataFrame} for the five star-schema tables."""
    dim_time = build_dim_time(df)
    dim_customer = build_dim_customer(df)
    dim_product = build_dim_product(df)
    dim_region = build_dim_region(df)
    fact = build_fact_sales(df, dim_customer, dim_product, dim_region)
    return {"dim_time": dim_time, "dim_customer": dim_customer, "dim_product": dim_product,
            "dim_region": dim_region, "fact_sales": fact}


# =====================================================================
# 2. SNOWFLAKE SCHEMA  (dimensions split into sub-tables / hierarchy)
# =====================================================================
def build_snowflake_schema(star: dict) -> dict:
    """Normalise Dim_Product (category > sub-category > product) and
    Dim_Region (country > region > state > city)."""
    p = star["dim_product"]
    # star region_key becomes the key of the lowest level (city) in the snowflake
    r = star["dim_region"].rename(columns={"region_key": "location_key"})

    cat = pd.DataFrame({"category": sorted(p["category"].unique())})
    cat.insert(0, "category_key", range(1, len(cat) + 1))

    sub = p[["category", "sub_category"]].drop_duplicates().sort_values(["category", "sub_category"])
    sub = sub.merge(cat, on="category")[["sub_category", "category_key"]].reset_index(drop=True)
    sub.insert(0, "subcategory_key", range(1, len(sub) + 1))

    prod = p.merge(cat, on="category").merge(sub, on=["sub_category", "category_key"])
    prod = prod[["product_key", "product_id", "product_name", "subcategory_key"]]

    country = pd.DataFrame({"country": sorted(r["country"].unique())})
    country.insert(0, "country_key", range(1, len(country) + 1))

    reg = r[["country", "region"]].drop_duplicates().sort_values(["country", "region"])
    reg = reg.merge(country, on="country")[["region", "country_key"]].reset_index(drop=True)
    reg.insert(0, "region_key", range(1, len(reg) + 1))
    reg = reg.rename(columns={"region": "region_name"})

    st = r[["country", "region", "state"]].drop_duplicates().sort_values(["country", "region", "state"])
    st = st.merge(country, on="country").merge(reg.rename(columns={"region_name": "region"}),
                                               on=["region", "country_key"])
    st = st[["state", "region_key"]].reset_index(drop=True)
    st.insert(0, "state_key", range(1, len(st) + 1))
    st = st.rename(columns={"state": "state_name"})

    city = r.merge(country, on="country").merge(reg.rename(columns={"region_name": "region"}),
                                                on=["region", "country_key"])
    city = city.merge(st.rename(columns={"state_name": "state"}), on=["state", "region_key"])
    city = city[["location_key", "city", "state_key"]].rename(columns={"city": "city_name"})

    return {"snow_dim_category": cat, "snow_dim_subcategory": sub, "snow_dim_product": prod,
            "snow_dim_country": country, "snow_dim_region": reg, "snow_dim_state": st,
            "snow_dim_city": city.sort_values("location_key").reset_index(drop=True)}


# =====================================================================
# 3. STAR CONSTELLATION (FACT CONSTELLATION)  - two facts, shared dimensions
# =====================================================================
def build_fact_shipping(star: dict) -> pd.DataFrame:
    """
    Second fact table: GRAIN = one row per ORDER (not per line item).
    It shares Dim_Time, Dim_Customer and Dim_Region with Fact_Sales, which is
    exactly what makes the schema a "star constellation".
    """
    f = star["fact_sales"]
    t = star["dim_time"].set_index("time_key")["full_date"]
    g = (f.groupby("order_id", as_index=False)
          .agg(order_date_key=("order_date_key", "min"), ship_date_key=("ship_date_key", "min"),
               customer_key=("customer_key", "min"), region_key=("region_key", "min"),
               ship_mode=("ship_mode", "min"), line_items=("sales", "size"), order_sales=("sales", "sum")))
    order_dt = pd.to_datetime(g["order_date_key"].map(t))
    ship_dt = pd.to_datetime(g["ship_date_key"].map(t))
    g["shipping_days"] = (ship_dt - order_dt).dt.days
    g["order_sales"] = g["order_sales"].round(4)
    return g[["order_id", "order_date_key", "ship_date_key", "customer_key", "region_key",
              "ship_mode", "shipping_days", "line_items", "order_sales"]]


# =====================================================================
# 4. DATA MART  - a subject-oriented, denormalised slice for one department
# =====================================================================
def build_sales_mart(star: dict) -> pd.DataFrame:
    """Sales Data Mart = Fact_Sales joined to all its dimensions (what analysts query)."""
    f = star["fact_sales"]
    t = star["dim_time"][["time_key", "full_date", "year", "quarter", "month", "month_name"]]
    m = (f.merge(t, left_on="order_date_key", right_on="time_key")
          .merge(star["dim_customer"], on="customer_key")
          .merge(star["dim_product"], on="product_key")
          .merge(star["dim_region"], on="region_key"))
    return m[["order_id", "full_date", "year", "quarter", "month", "month_name", "customer_name", "segment",
              "product_name", "category", "sub_category", "region", "state", "city", "ship_mode",
              "sales", "quantity", "discount", "profit"]].rename(columns={"full_date": "order_date"})


# =====================================================================
# 5. TEXT CONTENT FOR THE THEORY / VIVA SIDE OF PRACTICAL 1
# =====================================================================
STAR_DIAGRAM = """
                         +----------------+
                         |    Dim_Time    |
                         | PK time_key    |
                         +-------+--------+
                                 | (order_date_key, ship_date_key)
+----------------+       +-------+--------------+       +----------------+
|  Dim_Customer  |       |      Fact_Sales      |       |  Dim_Product   |
| PK customer_key+-------+ PK sales_key         +-------+ PK product_key |
+----------------+       | FK order_date_key    |       +----------------+
                         | FK ship_date_key     |
                         | FK customer_key      |       +----------------+
                         | FK product_key       +-------+   Dim_Region   |
                         | FK region_key        |       | PK region_key  |
                         | order_id (degenerate)|       +----------------+
                         | sales, quantity,     |
                         | discount, profit     |
                         +----------------------+
"""

SNOWFLAKE_DIAGRAM = """
 Dim_Product is split into 3 tables         Dim_Region is split into 4 tables

 snow_dim_category                           snow_dim_country
        |  (1 : many)                               |
 snow_dim_subcategory                        snow_dim_region
        |                                           |
 snow_dim_product ---> Fact_Sales            snow_dim_state
                                                    |
                                             snow_dim_city ---> Fact_Sales
 (Dim_Time and Dim_Customer stay unchanged)
"""

CONSTELLATION_DIAGRAM = """
  Fact_Sales (grain: order LINE ITEM)         Fact_Shipping (grain: ORDER)
  measures: sales, quantity, discount,        measures: shipping_days, line_items,
            profit                                      order_sales
        \\                                         /
         \\                                       /
          +--- Dim_Time  (conformed / shared) ---+
          +--- Dim_Customer (conformed / shared) +
          +--- Dim_Region (conformed / shared) --+
   Fact_Sales also uses Dim_Product (not needed by Fact_Shipping)
"""

THEORY = {
    "Data Modeling": """
**Data modeling** is planning how data is organised in the warehouse. We use **dimensional modeling**
(Ralph Kimball): data is split into **fact tables** (numbers we measure) and **dimension tables**
(the descriptive context: who, what, where, when).

Four design steps used in this project:
1. **Business process** - retail sales.
2. **Grain** - one row per order line item.
3. **Dimensions** - Time, Customer, Product, Region.
4. **Facts (measures)** - Sales, Quantity, Discount, Profit.
""",
    "Types of Dimensions": """
| Type | Meaning | In this project |
|---|---|---|
| **Conformed** | Same dimension shared by many facts | Dim_Time, Dim_Customer, Dim_Region are shared by Fact_Sales and Fact_Shipping |
| **Role-playing** | One dimension used several times in a fact | Dim_Time is used as **order date** and **ship date** |
| **Degenerate** | A key kept in the fact table with no dimension table of its own | `order_id` |
| **Junk** | Low-cardinality flags/codes grouped together | `ship_mode` (kept in fact for simplicity) |
| **Slowly Changing (SCD)** | Attributes that change over time (Type 1 overwrite, Type 2 new row) | A customer's segment could change - Type 2 would keep history |
| **Static / Date** | Loaded once, rarely changes | Dim_Time |
""",
    "Types of Facts": """
| Type | Meaning | Example |
|---|---|---|
| **Transaction fact** | One row per event | **Fact_Sales** (each order line) |
| **Periodic snapshot** | State at regular intervals | Month-end stock level |
| **Accumulating snapshot** | One row per process, updated as it progresses | Order > Ship > Deliver (**Fact_Shipping** is similar) |
| **Factless fact** | Records an event with no numeric measure | Student attendance |
""",
    "Granularity": """
**Granularity (grain)** = the level of detail of ONE row in the fact table.

* `Fact_Sales` grain: **one product on one order** (finest/atomic grain - allows any roll-up later).
* `Fact_Shipping` grain: **one order**.

Rule: *always choose the lowest grain you can; you can summarise upward but never drill below the grain.*
""",
    "Measures": """
| Measure | Category | Why |
|---|---|---|
| Sales | **Additive** | Can be summed across ALL dimensions |
| Quantity | **Additive** | Can be summed across ALL dimensions |
| Profit | **Additive** | Can be summed across ALL dimensions |
| Discount (a %) | **Non-additive** | Percentages cannot be summed - use an average |
| Profit Margin = Profit / Sales | **Non-additive (derived)** | Must be recalculated from summed Profit and Sales |
| Account balance (not in this dataset) | **Semi-additive** | Sum across customers, but not across time |
""",
    "Data Mart": """
A **data mart** is a small, subject-focused part of the warehouse built for one department.
Here we create views (see `database/data_mart.sql`):

* `mart_sales` - denormalised Sales mart (Fact_Sales joined to every dimension)
* `mart_region_performance` - for regional managers
* `mart_customer_summary` - for the marketing team
* `mart_product_performance` - for the merchandising team
""",
    "Case Study": """
**Case study: Superstore retail chain**

*Problem:* Management cannot answer "Which region and category make a profit each quarter?" because data sits in one
flat spreadsheet.

*Design decisions*
1. **Process:** sales. **Grain:** order line item.
2. **Dimensions:** Time (year > quarter > month > day), Product (category > sub-category > product),
   Customer (segment > customer), Region (country > region > state > city).
3. **Facts:** sales, quantity, discount, profit.
4. **Schema choice:** Star schema for fast, simple queries. Snowflake saves a little space but needs more joins.
   A second business process (shipping) is added as `Fact_Shipping`, giving a star constellation.

*Result:* Questions such as "profit by region per quarter" become one simple join + GROUP BY (see OLAP practical).
""",
    "Keys": """
* **Primary key (PK):** uniquely identifies a row. Example: `Dim_Product.product_key`.
* **Surrogate key:** a meaningless integer generated by the warehouse (`product_key`) instead of using the
  business key (`product_id`). It is stable and fast to join.
* **Foreign key (FK):** a column that points to a primary key in another table. Example:
  `Fact_Sales.product_key -> Dim_Product.product_key`.
* **Relationship:** each dimension row can appear in MANY fact rows (**one-to-many**).
""",
}

STAR_VS_SNOWFLAKE = pd.DataFrame({
    "Point": ["Dimension tables", "Joins needed", "Query speed", "Storage", "Redundancy", "Ease of understanding"],
    "Star Schema": ["Denormalised (one table per dimension)", "Fewer", "Faster", "Slightly more", "Some repeated text",
                    "Very easy"],
    "Snowflake Schema": ["Normalised (split into sub-tables)", "More", "Slower", "Slightly less", "Minimal",
                         "More complex"],
})


def main():
    from modules.data_loader import load_clean_data

    df, _, source, is_sample = load_clean_data()
    print("Data source:", source, "(SYNTHETIC)" if is_sample else "")
    star = build_star_schema(df)
    snow = build_snowflake_schema(star)
    star["fact_shipping"] = build_fact_shipping(star)
    print("\nSTAR SCHEMA / CONSTELLATION tables:")
    for name, t in star.items():
        print(f"  {name:15s} {t.shape[0]:>7,} rows x {t.shape[1]} cols")
    print("\nSNOWFLAKE tables:")
    for name, t in snow.items():
        print(f"  {name:22s} {t.shape[0]:>7,} rows x {t.shape[1]} cols")
    print("\nFact_Sales sample:")
    print(star["fact_sales"].head().to_string(index=False))


if __name__ == "__main__":
    main()
