-- =====================================================================
-- database/schema.sql      PRACTICAL 1 : Data Warehouse (STAR SCHEMA)
-- Creates the 4 dimension tables + Fact_Sales (+ Fact_Shipping, which
-- turns the star into a STAR CONSTELLATION).
--
-- Run it AFTER creating the database (see README, Step 5), e.g.:
--   psql -U postgres -d sales_dw -f database/schema.sql
-- Or simply run:  python database/load_warehouse.py   (does everything)
--
-- NOTE: please do not use the percent sign in these .sql files - the
-- Python loader sends the text to PostgreSQL as-is.
-- =====================================================================

-- Start clean so the script can be re-run safely
DROP TABLE IF EXISTS fact_shipping CASCADE;
DROP TABLE IF EXISTS fact_sales    CASCADE;
DROP TABLE IF EXISTS dim_time      CASCADE;
DROP TABLE IF EXISTS dim_customer  CASCADE;
DROP TABLE IF EXISTS dim_product   CASCADE;
DROP TABLE IF EXISTS dim_region    CASCADE;

-- ---------------------------------------------------------------------
-- DIMENSION TABLES  (descriptive context: when / who / what / where)
-- Each has a SURROGATE PRIMARY KEY (an integer made by the warehouse).
-- ---------------------------------------------------------------------
CREATE TABLE dim_time (
    time_key      INTEGER  PRIMARY KEY,          -- 20161108 = 8 Nov 2016
    full_date     DATE     NOT NULL UNIQUE,
    day_of_month  SMALLINT NOT NULL,
    month         SMALLINT NOT NULL CHECK (month BETWEEN 1 AND 12),
    month_name    VARCHAR(12) NOT NULL,
    quarter       SMALLINT NOT NULL CHECK (quarter BETWEEN 1 AND 4),
    year          SMALLINT NOT NULL,
    day_name      VARCHAR(12) NOT NULL,
    is_weekend    BOOLEAN  NOT NULL
);

CREATE TABLE dim_customer (
    customer_key   INTEGER PRIMARY KEY,
    customer_id    VARCHAR(20)  NOT NULL,        -- business key from the CSV
    customer_name  VARCHAR(100) NOT NULL,
    segment        VARCHAR(30)  NOT NULL         -- Consumer / Corporate / Home Office
);

CREATE TABLE dim_product (
    product_key   INTEGER PRIMARY KEY,
    product_id    VARCHAR(30)  NOT NULL,
    product_name  VARCHAR(255) NOT NULL,
    category      VARCHAR(50)  NOT NULL,         -- Furniture / Office Supplies / Technology
    sub_category  VARCHAR(50)  NOT NULL
);

CREATE TABLE dim_region (
    region_key  INTEGER PRIMARY KEY,
    country     VARCHAR(50)  NOT NULL,
    region      VARCHAR(30)  NOT NULL,           -- West / East / Central / South
    state       VARCHAR(60)  NOT NULL,
    city        VARCHAR(80)  NOT NULL
);

-- ---------------------------------------------------------------------
-- FACT TABLE 1 : Fact_Sales
-- GRAIN = one row per order line item (one product on one order)
-- ---------------------------------------------------------------------
CREATE TABLE fact_sales (
    sales_key       SERIAL PRIMARY KEY,
    row_id          INTEGER,                                    -- original Row ID
    order_id        VARCHAR(30) NOT NULL,                       -- degenerate dimension
    order_date_key  INTEGER NOT NULL REFERENCES dim_time(time_key),      -- role: order date
    ship_date_key   INTEGER NOT NULL REFERENCES dim_time(time_key),      -- role: ship date
    customer_key    INTEGER NOT NULL REFERENCES dim_customer(customer_key),
    product_key     INTEGER NOT NULL REFERENCES dim_product(product_key),
    region_key      INTEGER NOT NULL REFERENCES dim_region(region_key),
    ship_mode       VARCHAR(30) NOT NULL,
    -- MEASURES
    sales           NUMERIC(14,4) NOT NULL,                     -- additive
    quantity        INTEGER       NOT NULL,                     -- additive
    discount        NUMERIC(4,2)  NOT NULL,                     -- non-additive (a rate)
    profit          NUMERIC(14,4) NOT NULL                      -- additive
);

-- ---------------------------------------------------------------------
-- FACT TABLE 2 : Fact_Shipping  (makes this a STAR CONSTELLATION)
-- GRAIN = one row per order. Shares Dim_Time, Dim_Customer, Dim_Region.
-- ---------------------------------------------------------------------
CREATE TABLE fact_shipping (
    shipping_key    SERIAL PRIMARY KEY,
    order_id        VARCHAR(30) NOT NULL UNIQUE,
    order_date_key  INTEGER NOT NULL REFERENCES dim_time(time_key),
    ship_date_key   INTEGER NOT NULL REFERENCES dim_time(time_key),
    customer_key    INTEGER NOT NULL REFERENCES dim_customer(customer_key),
    region_key      INTEGER NOT NULL REFERENCES dim_region(region_key),
    ship_mode       VARCHAR(30) NOT NULL,
    shipping_days   INTEGER,
    line_items      INTEGER NOT NULL,
    order_sales     NUMERIC(14,4) NOT NULL
);

-- Indexes on foreign keys make the star joins fast
CREATE INDEX idx_fs_order_date ON fact_sales(order_date_key);
CREATE INDEX idx_fs_customer   ON fact_sales(customer_key);
CREATE INDEX idx_fs_product    ON fact_sales(product_key);
CREATE INDEX idx_fs_region     ON fact_sales(region_key);
CREATE INDEX idx_fs_order_id   ON fact_sales(order_id);
