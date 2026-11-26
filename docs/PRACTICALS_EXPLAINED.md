# The six practicals explained

Simple explanations to read before the demonstration. Each section says **what it is, what we did, and which file**.

---

## Practical 1 - Design Data Warehouse (`modules/data_warehouse.py`, `database/schema.sql`)

**Data warehouse:** a database designed for *analysis* (history, summaries), not for day-to-day transactions.
We use **dimensional modeling**: numbers go in a **fact table**, descriptions go in **dimension tables**.

| Table | Kind | Key columns | Content |
|---|---|---|---|
| `fact_sales` | Fact | PK `sales_key`; FKs to every dimension | measures: sales, quantity, discount, profit |
| `dim_time` | Dimension | PK `time_key` (e.g. 20161108) | date, month, quarter, year |
| `dim_customer` | Dimension | PK `customer_key` | customer id, name, segment |
| `dim_product` | Dimension | PK `product_key` | product, sub-category, category |
| `dim_region` | Dimension | PK `region_key` | city, state, region, country |
| `fact_shipping` | 2nd fact | PK `shipping_key` | one row per order: shipping days, line items |

* **Primary key:** uniquely identifies a row. **Foreign key:** points to a primary key in another table
  (`fact_sales.product_key` -> `dim_product.product_key`). **Relationship:** one dimension row, many fact rows.
* **Grain:** one row per order line item.
* **Measure types:** additive (sales, quantity, profit), non-additive (discount %, profit margin), semi-additive (balances).
* **Dimension types:** conformed (shared), role-playing (Dim_Time as order date and ship date), degenerate (`order_id`),
  junk, slowly changing.
* **Star schema:** fact in the centre, one denormalised table per dimension: few joins, fast, simple.
* **Snowflake schema:** dimensions split into sub-tables (`snowflake_schema.sql`): less repetition, more joins.
* **Star constellation:** several fact tables share dimensions (`fact_sales` + `fact_shipping`).
* **Data mart:** a small subject-specific part of the warehouse (SQL views in `star_schema.sql`).
* **Case study:** retail chain Superstore; business question "profit by region per quarter".

## Practical 2 - OLAP (`modules/olap_analysis.py`, `database/olap_queries.sql`)

OLAP = looking at the same numbers from different angles (the "cube": Time x Region x Product).

| Operation | Meaning | SQL idea |
|---|---|---|
| **Roll-up** | go UP a hierarchy (region -> all regions) | `GROUP BY ROLLUP (year, region)` |
| **Drill-down** | go DOWN (year -> quarter -> month) | group by finer columns |
| **Slice** | fix ONE dimension (year = 2017) | `WHERE year = 2017` |
| **Dice** | filter several dimensions at once | `WHERE year IN (...) AND category IN (...) AND region IN (...)` |
| **Pivot** | rotate rows into columns | `SUM(...) FILTER (WHERE category = ...)` |
| **Data cube** | totals for every combination of dimensions | `GROUP BY CUBE (year, region, category)` |

With 3 dimensions the cube has 2^3 = 8 groupings (`grouping_id` 0 to 7).

## Practical 3 - Data Wrangling (`modules/data_wrangling.py`)

Turn raw data into analysis-ready data: **load > inspect > fix types > remove duplicates > handle missing values >
handle outliers > transform > aggregate > export > visualise.**

* Missing numbers -> median; missing text -> "Unknown"; rows missing key fields -> dropped.
* **Outliers:** IQR rule (below Q1 - 1.5 IQR or above Q3 + 1.5 IQR). We keep them and create *capped* columns.
* **Transformation:** Year, Quarter, Month, Shipping Days, Profit Margin, Discount Band.
* **Charts:** sales by category, profit by region, monthly trend, top 10 products, discount vs sales.

## Practical 4 - Regression (`modules/regression.py`)

| Model | Predicts | Used when |
|---|---|---|
| Simple linear | a number from ONE variable | one clear driver (Sales vs Quantity) |
| Multiple linear | a number from SEVERAL variables | many drivers (quantity, discount, region, category) |
| Polynomial | a number, curved relationship | a straight line under-fits |
| Logistic | a CATEGORY (High / Low Sales) | classification, output is a probability |

* **Split:** 80% training, 20% testing (`random_state=42` makes it repeatable).
* **Regression metrics:** MAE (average error), MSE (average squared error), RMSE (error in sales units), R² (share of variation explained).
* **Classification metrics:** accuracy, precision, recall, confusion matrix.
* The page also fits a simple **monthly sales forecast** (a trend line extended into the future).

## Practical 5 - Association Rules (`modules/association.py`)

Market basket analysis: *"customers who buy A also buy B"*. Basket = one Order ID; items = products.

* **Support** = share of orders containing the itemset. **Confidence** = P(B | A). **Lift** = confidence / support(B).
* **Lift > 1** means a real positive association. **Apriori** counts itemsets level by level and prunes any itemset
  containing an infrequent subset.
* MLxtend functions used: `TransactionEncoder`, `apriori`, `association_rules`.

## Practical 6 - Decision Tree (`modules/decision_tree.py`)

A tree of yes/no questions that classifies each sale as **High Sales** or **Low Sales** (above or below the median).

* **Entropy** = -sum(p log2 p): disorder of a node (0 pure, 1 perfectly mixed for two classes).
* **Information gain** = parent entropy - weighted child entropy. The tree picks the split with the highest gain.
* **Gini index** = 1 - sum(p²): another impurity measure (0 pure, 0.5 mixed). Default in scikit-learn.
* **Over-fitting:** a very deep tree memorises the training data; `max_depth` and `min_samples_leaf` limit this.
* Metrics: accuracy, precision, recall, F1-score, confusion matrix. The page shows a worked entropy/gain example
  calculated from your own data.

## Practical 7 - Hypothesis tests: Z, T, F, Chi-square (`modules/hypothesis_tests.py`)

Decide with data whether an effect is real or just chance. **H0** = no effect, **H1** = effect. If **p-value < alpha (0.05)** reject H0.

| Test | Used for | Statistic | Example in the project |
|---|---|---|---|
| **Z-test** | mean vs value / two means, sigma known or n >= 30 | z = (x̄ - μ0) / (σ/√n) | Do East and West regions have different mean profit? |
| **T-test** | same, sigma unknown (one-sample, two-sample, paired) | t = (x̄ - μ0) / (s/√n) | Is mean quantity 3.5? Year A vs year B per sub-category (paired) |
| **F-test** | compare two variances; ANOVA compares 3+ means | F = s1² / s2² | Is profit equally spread in two regions? Do all regions have the same mean sales? |
| **Chi-square** | two categorical variables (independence) or a distribution (goodness of fit) | χ² = Σ(O-E)²/E | Is Category related to Region? |

## Practical 8 - Gain Ratio and Gini Index (`modules/gain_analysis.py`)

Attribute-selection measures that decide which column a decision tree splits on first.
* **Information gain** = Entropy(parent) - weighted Entropy(children). Biased towards attributes with many values.
* **Split info** = -Σ (|Dj|/|D|) log2(|Dj|/|D|). **Gain ratio** = Gain / SplitInfo (C4.5) fixes that bias.
* **Gini index** of a split = Σ (|Dj|/|D|) × Gini(Dj); the lowest value (highest Gini gain) wins (CART).
* Database connection: with PostgreSQL mode, SQL `GROUP BY` counts the High/Low sales per attribute value and Python applies the formulas.
