-- =====================================================================
-- database/snowflake_schema.sql    PRACTICAL 1 : SNOWFLAKE SCHEMA
-- Normalises the star dimensions (no repeated text):
--   Dim_Product -> category > sub_category > product
--   Dim_Region  -> country > region > state > city
-- Run AFTER schema.sql and after the data is loaded.
-- It fills the new tables from the star dimension tables using SQL.
-- =====================================================================

DROP VIEW  IF EXISTS snow_sales_view      CASCADE;
DROP TABLE IF EXISTS snow_dim_product     CASCADE;
DROP TABLE IF EXISTS snow_dim_subcategory CASCADE;
DROP TABLE IF EXISTS snow_dim_category    CASCADE;
DROP TABLE IF EXISTS snow_dim_city        CASCADE;
DROP TABLE IF EXISTS snow_dim_state       CASCADE;
DROP TABLE IF EXISTS snow_dim_region      CASCADE;
DROP TABLE IF EXISTS snow_dim_country     CASCADE;

-- ---------------- product hierarchy ----------------
CREATE TABLE snow_dim_category (
    category_key SERIAL PRIMARY KEY,
    category     VARCHAR(50) NOT NULL UNIQUE
);
CREATE TABLE snow_dim_subcategory (
    subcategory_key SERIAL PRIMARY KEY,
    sub_category    VARCHAR(50) NOT NULL,
    category_key    INTEGER NOT NULL REFERENCES snow_dim_category(category_key),
    UNIQUE (sub_category, category_key)
);
CREATE TABLE snow_dim_product (
    product_key     INTEGER PRIMARY KEY,                -- same key as Dim_Product
    product_id      VARCHAR(30)  NOT NULL,
    product_name    VARCHAR(255) NOT NULL,
    subcategory_key INTEGER NOT NULL REFERENCES snow_dim_subcategory(subcategory_key)
);

INSERT INTO snow_dim_category (category)
SELECT DISTINCT category FROM dim_product ORDER BY category;

INSERT INTO snow_dim_subcategory (sub_category, category_key)
SELECT DISTINCT p.sub_category, c.category_key
FROM dim_product p JOIN snow_dim_category c ON c.category = p.category
ORDER BY c.category_key, p.sub_category;

INSERT INTO snow_dim_product (product_key, product_id, product_name, subcategory_key)
SELECT p.product_key, p.product_id, p.product_name, s.subcategory_key
FROM dim_product p
JOIN snow_dim_category    c ON c.category = p.category
JOIN snow_dim_subcategory s ON s.sub_category = p.sub_category AND s.category_key = c.category_key;

-- ---------------- location hierarchy ----------------
CREATE TABLE snow_dim_country (
    country_key SERIAL PRIMARY KEY,
    country     VARCHAR(50) NOT NULL UNIQUE
);
CREATE TABLE snow_dim_region (
    region_key  SERIAL PRIMARY KEY,
    region_name VARCHAR(30) NOT NULL,
    country_key INTEGER NOT NULL REFERENCES snow_dim_country(country_key),
    UNIQUE (region_name, country_key)
);
CREATE TABLE snow_dim_state (
    state_key   SERIAL PRIMARY KEY,
    state_name  VARCHAR(60) NOT NULL,
    region_key  INTEGER NOT NULL REFERENCES snow_dim_region(region_key),
    UNIQUE (state_name, region_key)
);
CREATE TABLE snow_dim_city (
    location_key INTEGER PRIMARY KEY,                   -- same key as Dim_Region.region_key
    city_name    VARCHAR(80) NOT NULL,
    state_key    INTEGER NOT NULL REFERENCES snow_dim_state(state_key)
);

INSERT INTO snow_dim_country (country)
SELECT DISTINCT country FROM dim_region ORDER BY country;

INSERT INTO snow_dim_region (region_name, country_key)
SELECT DISTINCT r.region, c.country_key
FROM dim_region r JOIN snow_dim_country c ON c.country = r.country
ORDER BY r.region;

INSERT INTO snow_dim_state (state_name, region_key)
SELECT DISTINCT r.state, sr.region_key
FROM dim_region r
JOIN snow_dim_country c  ON c.country = r.country
JOIN snow_dim_region  sr ON sr.region_name = r.region AND sr.country_key = c.country_key
ORDER BY r.state;

INSERT INTO snow_dim_city (location_key, city_name, state_key)
SELECT r.region_key, r.city, ss.state_key
FROM dim_region r
JOIN snow_dim_country c  ON c.country = r.country
JOIN snow_dim_region  sr ON sr.region_name = r.region AND sr.country_key = c.country_key
JOIN snow_dim_state   ss ON ss.state_name = r.state   AND ss.region_key = sr.region_key;

-- ---------------- the extra JOINS the snowflake needs ----------------
-- Compare with the star query: sales by category and region. Snowflake needs
-- 7 joins; the star schema needs only 2.
CREATE VIEW snow_sales_view AS
SELECT  cat.category, sub.sub_category, sp.product_name,
        reg.region_name AS region, st.state_name AS state, ci.city_name AS city,
        f.sales, f.quantity, f.profit
FROM fact_sales f
JOIN snow_dim_product     sp  ON sp.product_key      = f.product_key
JOIN snow_dim_subcategory sub ON sub.subcategory_key = sp.subcategory_key
JOIN snow_dim_category    cat ON cat.category_key    = sub.category_key
JOIN snow_dim_city        ci  ON ci.location_key     = f.region_key
JOIN snow_dim_state       st  ON st.state_key        = ci.state_key
JOIN snow_dim_region      reg ON reg.region_key      = st.region_key;
