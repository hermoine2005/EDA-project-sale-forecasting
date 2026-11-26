"""
database/load_warehouse.py
ONE command that builds the whole warehouse inside PostgreSQL:

    python database/load_warehouse.py

Steps: create database (if missing) -> create tables (schema.sql) -> clean the CSV
-> load dimensions and facts -> create snowflake tables -> create data-mart views.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.data_warehouse import build_fact_shipping, build_star_schema
from modules.utils import SQL_DIR

LOAD_ORDER = ["dim_time", "dim_customer", "dim_product", "dim_region", "fact_sales", "fact_shipping"]


def run_sql_file(engine, filename):
    """Execute a whole .sql file (it may contain many statements)."""
    sql = (SQL_DIR / filename).read_text(encoding="utf-8")
    raw = engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute(sql)
        raw.commit()
    except Exception:
        raw.rollback()
        raise
    finally:
        raw.close()


def load_warehouse(df, engine, log=print):
    """Load the cleaned dataframe into PostgreSQL. Returns {table: row_count}."""
    from sqlalchemy import text

    log("Creating tables from schema.sql ...")
    run_sql_file(engine, "schema.sql")

    star = build_star_schema(df)
    star["fact_shipping"] = build_fact_shipping(star)
    for name in LOAD_ORDER:
        table = star[name]
        log(f"Loading {name}: {len(table):,} rows ...")
        table.to_sql(name, engine, if_exists="append", index=False, method="multi", chunksize=1000)

    log("Creating snowflake tables (snowflake_schema.sql) ...")
    run_sql_file(engine, "snowflake_schema.sql")
    log("Creating data mart views (star_schema.sql) ...")
    run_sql_file(engine, "star_schema.sql")

    counts = {}
    with engine.connect() as conn:
        for name in LOAD_ORDER + ["snow_dim_category", "snow_dim_city"]:
            counts[name] = conn.execute(text(f"SELECT COUNT(*) FROM {name}")).scalar()
    log("Done.")
    return counts


def main():
    from database.connection import create_database_if_missing, get_engine, test_connection
    from modules.data_loader import load_clean_data

    try:
        print(create_database_if_missing())
    except ImportError:
        print("ERROR: SQLAlchemy/psycopg2 missing. Run: pip install -r requirements.txt")
        return 1
    except Exception as e:                                           # noqa: BLE001
        print("ERROR while creating the database:", str(e).split("\n")[0])
        print("Check your .env file (user, password, host, port) and that PostgreSQL is running.")
        return 1

    ok, msg = test_connection()
    print(msg)
    if not ok:
        return 1

    df, _, source, is_sample = load_clean_data()
    print(f"Data source: {source}" + ("  (SYNTHETIC SAMPLE DATA)" if is_sample else ""))
    counts = load_warehouse(df, get_engine())
    print("\nRow counts:")
    for k, v in counts.items():
        print(f"  {k:22s} {v:>8,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
