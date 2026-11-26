"""
database/connection.py
Connects Python to PostgreSQL using SQLAlchemy + psycopg2.
The password is NEVER written in code: it is read from the ".env" file
(copy ".env.example" to ".env" and fill it in).
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:                       # python-dotenv missing: environment variables still work
    pass


def get_db_settings() -> dict:
    return {
        "host": os.getenv("DB_HOST", "localhost"),
        "port": os.getenv("DB_PORT", "5432"),
        "name": os.getenv("DB_NAME", "sales_dw"),
        "user": os.getenv("DB_USER", "postgres"),
        "password": os.getenv("DB_PASSWORD", ""),
    }


def make_url(database=None):
    """Build the SQLAlchemy URL (handles special characters in the password)."""
    from sqlalchemy.engine import URL
    s = get_db_settings()
    return URL.create("postgresql+psycopg2", username=s["user"], password=s["password"],
                      host=s["host"], port=int(s["port"]), database=database or s["name"])


def get_engine(database=None):
    """Return a SQLAlchemy engine. Raises ImportError if libraries are missing."""
    from sqlalchemy import create_engine
    return create_engine(make_url(database), pool_pre_ping=True)


def test_connection():
    """Returns (ok: bool, message: str). Never raises - safe to call from the dashboard."""
    try:
        from sqlalchemy import text
    except ImportError:
        return False, "SQLAlchemy is not installed. Run: pip install -r requirements.txt"
    s = get_db_settings()
    if not s["password"]:
        return False, "DB_PASSWORD is empty. Copy .env.example to .env and type your PostgreSQL password."
    try:
        engine = get_engine()
        with engine.connect() as conn:
            version = conn.execute(text("SELECT version()")).scalar()
        return True, f"Connected to database '{s['name']}' on {s['host']}:{s['port']} ({version.split(',')[0]})"
    except Exception as e:                                   # noqa: BLE001
        msg = str(e).split("\n")[0]
        if "does not exist" in msg:
            msg += "  -> Create the database first (README Step 5) or run: python database/load_warehouse.py"
        elif "password authentication failed" in msg:
            msg += "  -> Check DB_USER / DB_PASSWORD in your .env file."
        elif "could not connect" in msg or "Connection refused" in msg:
            msg += "  -> Is the PostgreSQL service running? Is DB_HOST / DB_PORT correct?"
        return False, f"Could not connect: {msg}"


def create_database_if_missing():
    """Create the database named in .env (connects to the default 'postgres' DB first)."""
    from sqlalchemy import text
    name = get_db_settings()["name"]
    admin = get_engine(database="postgres").execution_options(isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        exists = conn.execute(text("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": name}).scalar()
        if not exists:
            conn.execute(text(f'CREATE DATABASE "{name}"'))
            return f"Database '{name}' created."
    return f"Database '{name}' already exists."


if __name__ == "__main__":
    ok, message = test_connection()
    print(("SUCCESS: " if ok else "FAILED: ") + message)
