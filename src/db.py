"""SQLite connection helper. Migrations are applied manually: `sqlite3 data/rag.db < migrations/0001_initial.sql`."""

from __future__ import annotations

import sqlite3
from pathlib import Path


class SchemaMissingError(RuntimeError):
    pass


def connect(db_path: Path) -> sqlite3.Connection:
    """Open the app database with the settings every connection needs."""
    hint = f"Apply the schema first: sqlite3 {db_path} < migrations/0001_initial.sql"
    if not db_path.exists():  # sqlite3.connect would silently create an empty file
        raise SchemaMissingError(f"Database {db_path} not found. {hint}")
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")    # off by default in SQLite; ownership rules depend on it
    conn.execute("PRAGMA busy_timeout = 5000")  # wait instead of failing when another writer holds the lock
    conn.execute("PRAGMA journal_mode = WAL")   # readers don't block the writer
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'documents'").fetchone():
        conn.close()
        raise SchemaMissingError(f"Database {db_path} has no schema. {hint}")
    return conn
