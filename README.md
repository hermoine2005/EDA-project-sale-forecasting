# Sales Forecasting and Business Intelligence System

A beginner-friendly project that demonstrates **all Data Science practicals (1-8)** on the Sample Superstore dataset,
with a Streamlit dashboard and a PostgreSQL data warehouse.

| # | Practical | Where it lives | Dashboard page |
|---|---|---|---|
| 1 | Design Data Warehouse (star, snowflake, constellation) | `modules/data_warehouse.py`, `database/*.sql` | Data Warehouse |
| 2 | Analytical Data Preprocessing (OLAP) | `modules/olap_analysis.py`, `database/olap_queries.sql` | OLAP Analysis |
| 3 | Data Wrangling | `modules/data_wrangling.py` | Data Wrangling |
| 4 | Regression (simple, multiple, polynomial, logistic) | `modules/regression.py` | Regression |
| 5 | Association (Apriori) | `modules/association.py` | Association Analysis |
| 6 | Classification (decision tree) | `modules/decision_tree.py` | Decision Tree |
| 7 | Hypothesis tests: Z-test, T-test, F-test, Chi-square | `modules/hypothesis_tests.py` | Hypothesis Tests |
| 8 | Gain Ratio, Information Gain, Gini Index (CSV + PostgreSQL) | `modules/gain_analysis.py` | Gain Ratio & Gini Index |

More documents: [`docs/PRACTICALS_EXPLAINED.md`](docs/PRACTICALS_EXPLAINED.md) (theory of every practical) and
[`docs/VIVA_QA.md`](docs/VIVA_QA.md) (viva questions and answers).

---

## Folder structure

```
sales-forecasting-system/
├── app.py                      <- HOME dashboard  (run:  streamlit run app.py)
├── run_all.py                  <- runs all 6 practicals in the terminal
├── requirements.txt
├── README.md
├── .env.example                <- copy to ".env" and put your PostgreSQL password in it
├── dataset/
│   └── superstore.csv          <- YOU add this file (Step 4)
├── database/
│   ├── connection.py           <- Python <-> PostgreSQL (reads .env)
│   ├── load_warehouse.py       <- builds the whole warehouse in PostgreSQL
│   ├── schema.sql              <- star schema + fact constellation tables
│   ├── star_schema.sql         <- data mart views
│   ├── snowflake_schema.sql    <- snowflake tables
│   └── olap_queries.sql        <- Roll-up, Drill-down, Slice, Dice, Pivot, Cube
├── modules/                    <- the code of each practical
│   ├── data_loader.py   data_wrangling.py   data_warehouse.py   olap_analysis.py
│   ├── regression.py    association.py      decision_tree.py
│   ├── sample_data.py (synthetic test data)   utils.py   ui.py
├── pages/                      <- one dashboard page per practical (1_ to 6_)
├── outputs/
│   ├── cleaned_data.csv        <- created when you run Practical 3
│   └── charts/                 <- PNG charts created by Practical 3
├── tests/test_modules.py       <- quick self-check
└── docs/                       <- PRACTICALS_EXPLAINED.md, VIVA_QA.md
```

---

## Step 1 - Install the tools (Windows)

1. **Python 3.10 or newer** from <https://www.python.org/downloads/>. On the first installer screen tick
   **"Add python.exe to PATH"**. Check in a terminal: `python --version`
2. **VS Code** from <https://code.visualstudio.com/> and install the **Python** extension (Microsoft).
3. **PostgreSQL** (needed only for the database part, Step 5).

## Step 2 - Open the project in VS Code

1. Unzip `sales-forecasting-system.zip` (right-click > Extract All), e.g. to `C:\Projects\`.
2. VS Code > **File > Open Folder** > choose the `sales-forecasting-system` folder.
3. Open a terminal: **Terminal > New Terminal** (PowerShell). Make sure the path shown ends with `sales-forecasting-system`.

## Step 3 - Virtual environment and libraries

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

* The prompt should now start with `(venv)`.
* If PowerShell says *"running scripts is disabled"*, run this once and try again:
  `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`
* In VS Code press `Ctrl+Shift+P` > **Python: Select Interpreter** > choose the one inside `venv`.

## Step 4 - Add the dataset

1. Get the **Sample Superstore** dataset (the Tableau sample file, 9,994 rows). It is shared on Kaggle: search
   Kaggle for **"Superstore Dataset"** and download the file named **`Sample - Superstore.csv`**
   (or get Tableau's "Sample - Superstore" sample data and save it as CSV).
2. Check that it contains these columns: `Row ID, Order ID, Order Date, Ship Date, Ship Mode, Customer ID,
   Customer Name, Segment, Country, City, State, Postal Code, Region, Product ID, Category, Sub-Category,
   Product Name, Sales, Quantity, Discount, Profit`.
   *Some Kaggle copies (for example a "train.csv" version) have no Quantity / Discount / Profit columns. Those
   will NOT work: the app shows a message listing the missing columns.*
3. Copy the file into the **`dataset`** folder and rename it exactly **`superstore.csv`**:

   `sales-forecasting-system\dataset\superstore.csv`

   In VS Code you can drag the file into the `dataset` folder in the Explorer panel.
4. No dataset yet? The project **still runs**: it creates a clearly-labelled **synthetic sample file**
   (`dataset/synthetic_sample.csv`) so you can test. A red/yellow warning is shown on every page while it is in use.
   **Never present numbers from the synthetic data as real results.**

## Step 5 - PostgreSQL (the data warehouse)

### 5.1 Install
1. Download the Windows installer from <https://www.postgresql.org/download/windows/> (EDB installer).
2. Keep the defaults (port **5432**, tick *pgAdmin 4* and *Command Line Tools*).
3. When asked, set a password for the **postgres** user. **Remember it.**

### 5.2 Tell the project your password
1. In VS Code, copy `.env.example` and rename the copy to **`.env`** (same folder).
2. Open `.env` and change `DB_PASSWORD`:

```
DB_HOST=localhost
DB_PORT=5432
DB_NAME=sales_dw
DB_USER=postgres
DB_PASSWORD=the_password_you_chose
```

The password is only in `.env` (never in the code, and `.gitignore` keeps it out of GitHub).

### 5.3 Test the connection
```powershell
python database/connection.py
```
Expected: `SUCCESS: Connected to database 'sales_dw' ...`. The database does not exist yet? Step 5.4 creates it.

| Message | Fix |
|---|---|
| `password authentication failed` | wrong `DB_PASSWORD` / `DB_USER` in `.env` |
| `could not connect ... Connection refused` | PostgreSQL service is stopped: Windows search > *Services* > start `postgresql-x64-16` |
| `database "sales_dw" does not exist` | do Step 5.4 |

### 5.4 Create the database, tables and load the data (one command)
```powershell
python database/load_warehouse.py
```
This creates the database `sales_dw` (if missing), runs `schema.sql`, cleans your CSV, loads the dimension and fact
tables, builds the snowflake tables (`snowflake_schema.sql`) and the data-mart views (`star_schema.sql`).
It ends with a table of row counts. You can also click **Create / reload the warehouse** on the dashboard
(page *Data Warehouse* > *PostgreSQL* tab).

*Manual way (to show in the viva):* open **pgAdmin** > right-click *Databases* > *Create > Database* > name `sales_dw`;
then open the *Query Tool* and run `database/schema.sql`. Load the data with `load_warehouse.py`.

### 5.5 Run the OLAP queries
Choose any one:
* **psql**: `& "C:\Program Files\PostgreSQL\16\bin\psql.exe" -U postgres -d sales_dw -f database\olap_queries.sql`
  (change `16` to your PostgreSQL version).
* **pgAdmin**: select `sales_dw` > Query Tool > open `database/olap_queries.sql` > run a query block (F5).
* **Dashboard**: choose **PostgreSQL mode** in the sidebar, then open *OLAP Analysis* - it runs the SQL for you and
  shows the SQL text.
* **VS Code**: install the *SQLTools* + *SQLTools PostgreSQL Driver* extensions, add a connection to `sales_dw`
  and run queries from `olap_queries.sql`.

The expected output of every query is described in the comments of `olap_queries.sql`. The actual numbers come from
your dataset, so use the dashboard (or run the queries) to see them.

### If you do not have PostgreSQL
Use **CSV mode** (the default in the sidebar). Practicals 3, 4, 5 and 6 always work from the CSV file. Practicals 1 and 2
also work in CSV mode: the warehouse tables are built in memory and the OLAP operations run with pandas (same logic
as the SQL), so you can still demonstrate everything.

## Step 6 - Run the project

```powershell
streamlit run app.py
```
A browser tab opens (http://localhost:8501). Use the **sidebar** to move between the six practicals.

Without the dashboard (terminal only):
```powershell
python run_all.py                  # all practicals, printed in the terminal
python modules/regression.py       # or just one practical
python tests/test_modules.py       # self-check
```
`run_all.py` (or the *Data Wrangling* page) also writes `outputs/cleaned_data.csv` and the PNG charts in `outputs/charts/`.

---

## Design decisions (good to mention in the viva)

* **Grain** of `fact_sales` = one order line item; measures: sales, quantity, profit (additive), discount (non-additive).
* **Outliers are kept**, not deleted: big orders are real sales. They are detected with the IQR rule and *capped copies*
  (`Sales_Capped`, `Profit_Capped`) are used for the regression models.
* **Profit is not used to predict Sales** (it is calculated from sales, which would be data leakage).
* **High Sales / Low Sales** = above / below the **median** sales value, giving two balanced classes.
* **Logistic regression** is used as a *classifier* (High/Low), not to predict a number.
* **Apriori** on 1,800+ products gives tiny support values, so the page offers *Product Name*, *Sub-Category* and
  *Category* as the basket items and starts with a low minimum support.

## Troubleshooting

| Problem | Fix |
|---|---|
| `streamlit` is not recognised | the virtual environment is not active: run `venv\Scripts\Activate.ps1` |
| `ModuleNotFoundError: mlxtend` | `pip install -r requirements.txt` (the app still works with a slower built-in Apriori) |
| `psycopg2` install error | the project uses `psycopg2-binary`, which needs no compiler; update pip and retry |
| `UnicodeDecodeError` reading the CSV | already handled (UTF-8 / Windows-1252 are tried automatically) |
| Page shows *missing required columns* | your CSV is a different Superstore version (see Step 4) |
| Port 8501 is busy | `streamlit run app.py --server.port 8502` |
| Changed `.env` but nothing happens | stop (`Ctrl+C`) and start Streamlit again |

## What was tested while building this

The six practical modules, the PostgreSQL scripts (tables, snowflake, views and all six OLAP queries, on PostgreSQL 16)
and the page logic were run on synthetic data. The pieces that need libraries not available where the project was
built were **not run there** and are the first things to check on your machine: the real Streamlit rendering, the
SQLAlchemy/psycopg2 loading in `load_warehouse.py`, and MLxtend's Apriori (a small built-in Apriori covers the case
where MLxtend is missing). If anything fails, copy the error message and ask for a fix.
