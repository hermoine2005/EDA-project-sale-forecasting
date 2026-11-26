"""
modules/olap_analysis.py  -  PRACTICAL 2: OLAP (Roll-up, Drill-down, Slice, Dice, Pivot, Cube)

Every operation exists in TWO forms that give the same answer:
  * SQL  - runs in PostgreSQL (when an engine is passed in)        -> database/olap_queries.sql
  * pandas - runs on the in-memory warehouse (CSV mode, no database)

Run on its own (CSV mode):   python modules/olap_analysis.py
"""
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from modules.data_warehouse import build_sales_mart, build_star_schema

# --------------------------------------------------------------------- SQL
# :year, :years ... are parameters filled by SQLAlchemy (safe against SQL injection).
FROM_STAR = """
FROM    fact_sales f
JOIN    dim_time    t ON t.time_key    = f.order_date_key
JOIN    dim_region  r ON r.region_key  = f.region_key
JOIN    dim_product p ON p.product_key = f.product_key
"""

SQL = {
    "rollup": """
SELECT COALESCE(t.year::TEXT, 'ALL YEARS') AS year, COALESCE(r.region, 'ALL REGIONS') AS region,
       ROUND(SUM(f.sales), 2) AS total_sales, ROUND(SUM(f.profit), 2) AS total_profit
""" + FROM_STAR + """
GROUP BY ROLLUP (t.year, r.region)
ORDER BY t.year NULLS LAST, r.region NULLS LAST""",

    "drill_year": """
SELECT t.year, ROUND(SUM(f.sales), 2) AS total_sales, ROUND(SUM(f.profit), 2) AS total_profit
""" + FROM_STAR + """
GROUP BY t.year ORDER BY t.year""",

    "drill_quarter": """
SELECT t.year, t.quarter, ROUND(SUM(f.sales), 2) AS total_sales, ROUND(SUM(f.profit), 2) AS total_profit
""" + FROM_STAR + """
WHERE t.year = :year
GROUP BY t.year, t.quarter ORDER BY t.quarter""",

    "drill_month": """
SELECT t.year, t.quarter, t.month, t.month_name, ROUND(SUM(f.sales), 2) AS total_sales,
       ROUND(SUM(f.profit), 2) AS total_profit
""" + FROM_STAR + """
WHERE t.year = :year
GROUP BY t.year, t.quarter, t.month, t.month_name ORDER BY t.month""",

    "slice": """
SELECT r.region, p.category, ROUND(SUM(f.sales), 2) AS total_sales, ROUND(SUM(f.profit), 2) AS total_profit
""" + FROM_STAR + """
WHERE t.year = :year
GROUP BY r.region, p.category ORDER BY r.region, p.category""",

    "dice": """
SELECT t.year, r.region, p.category, ROUND(SUM(f.sales), 2) AS total_sales, ROUND(SUM(f.profit), 2) AS total_profit
""" + FROM_STAR + """
WHERE t.year = ANY(:years) AND p.category = ANY(:categories) AND r.region = ANY(:regions)
GROUP BY t.year, r.region, p.category ORDER BY t.year, r.region, p.category""",

    "pivot_source": """
SELECT r.region, p.category, ROUND(SUM(f.sales), 2) AS total_sales
""" + FROM_STAR + """
GROUP BY r.region, p.category""",

    "cube": """
SELECT COALESCE(t.year::TEXT, 'ALL') AS year, COALESCE(r.region, 'ALL') AS region,
       COALESCE(p.category, 'ALL') AS category,
       ROUND(SUM(f.sales), 2) AS total_sales, ROUND(SUM(f.profit), 2) AS total_profit,
       GROUPING(t.year, r.region, p.category) AS grouping_id
""" + FROM_STAR + """
GROUP BY CUBE (t.year, r.region, p.category)
ORDER BY grouping_id, t.year, r.region, p.category""",
}


def _run_sql(engine, name, params=None) -> pd.DataFrame:
    from sqlalchemy import text
    with engine.connect() as conn:
        df = pd.read_sql(text(SQL[name]), conn, params=params or {})
    for c in ("total_sales", "total_profit"):
        if c in df.columns:
            df[c] = df[c].astype(float)
    return df


# ------------------------------------------------------------------ pandas
def make_mart(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Build the flat 'sales mart' (fact joined to dimensions) from cleaned data."""
    return build_sales_mart(build_star_schema(df_clean))


def _agg(m, by):
    g = m.groupby(by, as_index=False).agg(total_sales=("sales", "sum"), total_profit=("profit", "sum"))
    g["total_sales"] = g["total_sales"].round(2)
    g["total_profit"] = g["total_profit"].round(2)
    return g


def _pd_rollup(m):
    detail = _agg(m, ["year", "region"])
    sub = _agg(m, ["year"]).assign(region="ALL REGIONS")
    grand = pd.DataFrame([{"year": "ALL YEARS", "region": "ALL REGIONS",
                           "total_sales": round(m["sales"].sum(), 2), "total_profit": round(m["profit"].sum(), 2)}])
    out = pd.concat([detail, sub], ignore_index=True)
    out["_k"] = out["region"].eq("ALL REGIONS")
    out = out.sort_values(["year", "_k", "region"]).drop(columns="_k")
    out["year"] = out["year"].astype(str)
    return pd.concat([out, grand], ignore_index=True)


def _pd_cube(m):
    dims = {"year": "year", "region": "region", "category": "category"}
    frames = []
    for k in range(len(dims), -1, -1):
        for combo in itertools.combinations(dims, k):
            if combo:
                g = _agg(m, list(combo))
            else:
                g = pd.DataFrame([{"total_sales": round(m["sales"].sum(), 2),
                                   "total_profit": round(m["profit"].sum(), 2)}])
            for d in dims:
                if d not in combo:
                    g[d] = "ALL"
            g["grouping_id"] = sum((0 if d in combo else 1) << (2 - i) for i, d in enumerate(dims))
            frames.append(g)
    out = pd.concat(frames, ignore_index=True)
    out["year"] = out["year"].astype(str)
    out = out[["year", "region", "category", "total_sales", "total_profit", "grouping_id"]]
    return out.sort_values(["grouping_id", "year", "region", "category"]).reset_index(drop=True)


# ------------------------------------------------------------ public API
# Each function: (mart_or_none, engine_or_none, options...) -> DataFrame
def rollup(mart=None, engine=None):
    return _run_sql(engine, "rollup") if engine is not None else _pd_rollup(mart)


def drilldown(level, year=None, mart=None, engine=None):
    """level = 'year', 'quarter' or 'month'."""
    if level not in ("year", "quarter", "month"):
        raise ValueError("level must be year, quarter or month")
    if engine is not None:
        return _run_sql(engine, f"drill_{level}", {"year": int(year)} if level != "year" else None)
    if level == "year":
        return _agg(mart, ["year"])
    m = mart[mart["year"] == int(year)]
    if level == "quarter":
        return _agg(m, ["year", "quarter"]).sort_values("quarter").reset_index(drop=True)
    return _agg(m, ["year", "quarter", "month", "month_name"]).sort_values("month").reset_index(drop=True)


def slice_cube(year, mart=None, engine=None):
    if engine is not None:
        return _run_sql(engine, "slice", {"year": int(year)})
    return _agg(mart[mart["year"] == int(year)], ["region", "category"])


def dice_cube(years, categories, regions, mart=None, engine=None):
    if engine is not None:
        return _run_sql(engine, "dice", {"years": [int(y) for y in years],
                                          "categories": list(categories), "regions": list(regions)})
    m = mart[mart["year"].isin([int(y) for y in years]) & mart["category"].isin(categories)
             & mart["region"].isin(regions)]
    return _agg(m, ["year", "region", "category"])


def pivot_table(mart=None, engine=None):
    """Regions down the side, product categories across the top (sum of sales)."""
    if engine is not None:
        long = _run_sql(engine, "pivot_source")
    else:
        long = _agg(mart, ["region", "category"])[["region", "category", "total_sales"]]
    pv = long.pivot_table(index="region", columns="category", values="total_sales", aggfunc="sum", fill_value=0)
    pv["Total"] = pv.sum(axis=1)
    pv.loc["Total"] = pv.sum()
    pv.columns.name = None
    return pv.round(2).reset_index()


def data_cube(mart=None, engine=None):
    return _run_sql(engine, "cube") if engine is not None else _pd_cube(mart)


CUBE_LEVELS = {0: "Year + Region + Category (most detailed)", 1: "Year + Region", 2: "Year + Category",
               3: "Year only", 4: "Region + Category", 5: "Region only", 6: "Category only",
               7: "Grand total"}


def main():
    from modules.data_loader import load_clean_data

    df, _, source, is_sample = load_clean_data()
    print("Data source:", source, "(SYNTHETIC)" if is_sample else "")
    mart = make_mart(df)
    year = int(mart["year"].max())
    print("\n1. ROLL-UP (year x region)\n", rollup(mart).head(8).to_string(index=False))
    print(f"\n2. DRILL-DOWN {year}: quarters\n", drilldown("quarter", year, mart).to_string(index=False))
    print(f"\n3. SLICE year={year}\n", slice_cube(year, mart).head(6).to_string(index=False))
    print("\n4. DICE\n", dice_cube([year], ["Furniture", "Technology"], ["West", "East"], mart).to_string(index=False))
    print("\n5. PIVOT\n", pivot_table(mart).to_string(index=False))
    print("\n6. DATA CUBE (first rows)\n", data_cube(mart).head(6).to_string(index=False))


if __name__ == "__main__":
    main()
