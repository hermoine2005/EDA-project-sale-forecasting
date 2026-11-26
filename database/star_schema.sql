-- =====================================================================
-- database/star_schema.sql     PRACTICAL 1 : DATA MARTS + STAR JOIN
-- Run AFTER schema.sql and after the data is loaded.
-- A data mart = a subject-focused, ready-to-query slice of the warehouse.
-- =====================================================================

DROP VIEW IF EXISTS mart_product_performance CASCADE;
DROP VIEW IF EXISTS mart_customer_summary    CASCADE;
DROP VIEW IF EXISTS mart_region_performance  CASCADE;
DROP VIEW IF EXISTS mart_sales               CASCADE;

-- Sales Data Mart: Fact_Sales joined to every dimension (the STAR JOIN)
CREATE VIEW mart_sales AS
SELECT  f.order_id,
        t.full_date AS order_date, t.year, t.quarter, t.month, t.month_name,
        c.customer_name, c.segment,
        p.product_name, p.category, p.sub_category,
        r.region, r.state, r.city,
        f.ship_mode,
        f.sales, f.quantity, f.discount, f.profit
FROM    fact_sales   f
JOIN    dim_time     t ON t.time_key     = f.order_date_key
JOIN    dim_customer c ON c.customer_key = f.customer_key
JOIN    dim_product  p ON p.product_key  = f.product_key
JOIN    dim_region   r ON r.region_key   = f.region_key;

-- Regional managers
CREATE VIEW mart_region_performance AS
SELECT  r.region, t.year,
        SUM(f.sales) AS total_sales, SUM(f.profit) AS total_profit,
        COUNT(DISTINCT f.order_id) AS orders
FROM    fact_sales f
JOIN    dim_region r ON r.region_key = f.region_key
JOIN    dim_time   t ON t.time_key   = f.order_date_key
GROUP BY r.region, t.year;

-- Marketing team
CREATE VIEW mart_customer_summary AS
SELECT  c.customer_key, c.customer_name, c.segment,
        COUNT(DISTINCT f.order_id) AS orders,
        SUM(f.sales) AS total_sales, SUM(f.profit) AS total_profit
FROM    fact_sales f
JOIN    dim_customer c ON c.customer_key = f.customer_key
GROUP BY c.customer_key, c.customer_name, c.segment;

-- Merchandising team
CREATE VIEW mart_product_performance AS
SELECT  p.category, p.sub_category, p.product_name,
        SUM(f.quantity) AS units_sold,
        SUM(f.sales) AS total_sales, SUM(f.profit) AS total_profit
FROM    fact_sales f
JOIN    dim_product p ON p.product_key = f.product_key
GROUP BY p.category, p.sub_category, p.product_name;

-- Example check: row counts of the whole star
-- SELECT 'fact_sales' AS tbl, COUNT(*) FROM fact_sales
-- UNION ALL SELECT 'dim_product', COUNT(*) FROM dim_product;
