-- =====================================================================
-- database/olap_queries.sql        PRACTICAL 2 : OLAP using SQL
-- Run in psql, pgAdmin or the VS Code SQLTools extension, e.g.
--   psql -U postgres -d sales_dw -f database/olap_queries.sql
-- (The year 2017 and values below are only examples - change them freely.)
-- The EXPECTED OUTPUT is whatever your data gives: the dashboard page
-- "OLAP Analysis" shows the live result of each query.
-- =====================================================================

-- ---------------------------------------------------------------------
-- 1. ROLL-UP : climb UP a hierarchy (detail -> summary).
--    Yearly and region-wise totals, plus year sub-totals and a grand total.
-- Expected output: one row per (year, region), one sub-total row per year
-- (region = 'ALL REGIONS') and one grand-total row (year = 'ALL YEARS').
-- ---------------------------------------------------------------------
SELECT  COALESCE(t.year::TEXT, 'ALL YEARS')  AS year,
        COALESCE(r.region,    'ALL REGIONS') AS region,
        ROUND(SUM(f.sales), 2)  AS total_sales,
        ROUND(SUM(f.profit), 2) AS total_profit
FROM    fact_sales f
JOIN    dim_time   t ON t.time_key   = f.order_date_key
JOIN    dim_region r ON r.region_key = f.region_key
GROUP BY ROLLUP (t.year, r.region)
ORDER BY t.year NULLS LAST, r.region NULLS LAST;

-- ---------------------------------------------------------------------
-- 2. DRILL-DOWN : go DOWN a hierarchy (summary -> detail).
--    Year  ->  Quarter  ->  Month
-- Expected output: 3 result tables, each more detailed than the last.
-- ---------------------------------------------------------------------
-- 2a. Year level
SELECT t.year, ROUND(SUM(f.sales), 2) AS total_sales
FROM fact_sales f JOIN dim_time t ON t.time_key = f.order_date_key
GROUP BY t.year ORDER BY t.year;

-- 2b. Drill down into QUARTERS of one year
SELECT t.year, t.quarter, ROUND(SUM(f.sales), 2) AS total_sales
FROM fact_sales f JOIN dim_time t ON t.time_key = f.order_date_key
WHERE t.year = 2017
GROUP BY t.year, t.quarter ORDER BY t.quarter;

-- 2c. Drill down into MONTHS of one year
SELECT t.year, t.quarter, t.month, t.month_name, ROUND(SUM(f.sales), 2) AS total_sales
FROM fact_sales f JOIN dim_time t ON t.time_key = f.order_date_key
WHERE t.year = 2017
GROUP BY t.year, t.quarter, t.month, t.month_name ORDER BY t.month;

-- ---------------------------------------------------------------------
-- 3. SLICE : fix ONE dimension value (here Year = 2017) -> a sub-cube.
-- Expected output: region x category sales for 2017 only.
-- ---------------------------------------------------------------------
SELECT r.region, p.category,
       ROUND(SUM(f.sales), 2) AS total_sales, ROUND(SUM(f.profit), 2) AS total_profit
FROM fact_sales f
JOIN dim_time    t ON t.time_key    = f.order_date_key
JOIN dim_region  r ON r.region_key  = f.region_key
JOIN dim_product p ON p.product_key = f.product_key
WHERE t.year = 2017
GROUP BY r.region, p.category ORDER BY r.region, p.category;

-- ---------------------------------------------------------------------
-- 4. DICE : choose values on TWO OR MORE dimensions -> a smaller sub-cube.
--    Here: years 2016-2017, categories Furniture + Technology, regions West + East.
-- ---------------------------------------------------------------------
SELECT t.year, r.region, p.category,
       ROUND(SUM(f.sales), 2) AS total_sales, ROUND(SUM(f.profit), 2) AS total_profit
FROM fact_sales f
JOIN dim_time    t ON t.time_key    = f.order_date_key
JOIN dim_region  r ON r.region_key  = f.region_key
JOIN dim_product p ON p.product_key = f.product_key
WHERE t.year IN (2016, 2017)
  AND p.category IN ('Furniture', 'Technology')
  AND r.region   IN ('West', 'East')
GROUP BY t.year, r.region, p.category ORDER BY t.year, r.region, p.category;

-- ---------------------------------------------------------------------
-- 5. PIVOT : rotate rows into columns. Regions down, categories across.
-- ---------------------------------------------------------------------
SELECT r.region,
       ROUND(SUM(f.sales) FILTER (WHERE p.category = 'Furniture'),       2) AS furniture,
       ROUND(SUM(f.sales) FILTER (WHERE p.category = 'Office Supplies'), 2) AS office_supplies,
       ROUND(SUM(f.sales) FILTER (WHERE p.category = 'Technology'),      2) AS technology,
       ROUND(SUM(f.sales), 2) AS total
FROM fact_sales f
JOIN dim_region  r ON r.region_key  = f.region_key
JOIN dim_product p ON p.product_key = f.product_key
GROUP BY r.region ORDER BY r.region;

-- ---------------------------------------------------------------------
-- 6. DATA CUBE : totals for EVERY combination of year, region and category
--    (2 x 2 x 2 = 8 grouping levels, from full detail to a grand total).
-- ---------------------------------------------------------------------
SELECT  COALESCE(t.year::TEXT, 'ALL')  AS year,
        COALESCE(r.region,    'ALL')   AS region,
        COALESCE(p.category,  'ALL')   AS category,
        ROUND(SUM(f.sales), 2)  AS total_sales,
        ROUND(SUM(f.profit), 2) AS total_profit,
        GROUPING(t.year, r.region, p.category) AS grouping_id   -- 0 = most detailed, 7 = grand total
FROM    fact_sales f
JOIN    dim_time    t ON t.time_key    = f.order_date_key
JOIN    dim_region  r ON r.region_key  = f.region_key
JOIN    dim_product p ON p.product_key = f.product_key
GROUP BY CUBE (t.year, r.region, p.category)
ORDER BY grouping_id, t.year, r.region, p.category;
