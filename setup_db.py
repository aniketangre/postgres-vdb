"""
Step 0: One-time database setup.
  - Creates the 'vectordb' database if it doesn't exist.
  - Enables the pgvector extension inside it.

LangChain's PGVector will create the vector tables itself on first use,
so this script only needs to run once.
"""

import os
import psycopg
from dotenv import load_dotenv

load_dotenv()

DB_USER     = os.environ["DB_USER"]
DB_PASSWORD = os.environ["DB_PASSWORD"]
DB_HOST     = os.getenv("DB_HOST", "localhost")
DB_PORT     = os.getenv("DB_PORT", "5432")
DB_NAME     = os.environ["DB_NAME"]


def create_database():
    # Use keyword args instead of a URL — avoids issues with special chars in password
    with psycopg.connect(
        host=DB_HOST, port=DB_PORT, user=DB_USER, password=DB_PASSWORD,
        dbname="postgres", autocommit=True
    ) as conn:
        exists = conn.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s", (DB_NAME,)
        ).fetchone()
        if not exists:
            conn.execute(f'CREATE DATABASE "{DB_NAME}"')
            print(f"Created database '{DB_NAME}'.")
        else:
            print(f"Database '{DB_NAME}' already exists.")


def enable_pgvector():
    with psycopg.connect(
        host=DB_HOST, port=DB_PORT, user=DB_USER, password=DB_PASSWORD,
        dbname=DB_NAME, autocommit=True
    ) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        print("pgvector extension enabled.")


if __name__ == "__main__":
    create_database()
    enable_pgvector()
    print("\nDone. Run 01_ingest.py next.")
