"""SQLite connection helper and migration runner.

Each file in migrations/ is NNNN_name.sql and ends with `PRAGMA user_version = N;`.
`ariadne db migrate` (or `migrate(path)`) applies the ones the database hasn't seen yet.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

MIGRATIONS_DIR = Path(__file__).resolve().parents[1] / "migrations"
NOW = "strftime('%Y-%m-%dT%H:%M:%SZ', 'now')"   # SQL expression: current time as ISO-8601 UTC text


class SchemaMissingError(RuntimeError):
    pass


def _migrations() -> list[tuple[int, Path]]:
    found = []
    for p in sorted(MIGRATIONS_DIR.glob("*.sql")):
        m = re.match(r"(\d+)_", p.name)
        if m:
            found.append((int(m.group(1)), p))
    return found


LATEST_VERSION = max((n for n, _ in _migrations()), default=0)


def _version(conn: sqlite3.Connection) -> int:
    v = conn.execute("PRAGMA user_version").fetchone()[0]
    if v == 0 and conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='documents'").fetchone():
        return 1  # 0001 applied by hand before migrations recorded their version
    return v


def migrate(db_path: Path) -> list[str]:
    """Create the database if needed and apply pending migrations. Returns the files applied."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    applied = []
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        current = _version(conn)
        for n, path in _migrations():
            if n <= current:
                continue
            conn.executescript(path.read_text(encoding="utf-8"))
            conn.execute(f"PRAGMA user_version = {n}")
            applied.append(path.name)
    finally:
        conn.close()
    return applied


def connect(db_path: Path) -> sqlite3.Connection:
    """Open the app database with the settings every connection needs.

    check_same_thread is off so the API's worker and request threads can each open their own connection
    through this helper; a single connection must still not be shared between threads concurrently.
    """
    hint = f"Create/update the schema first: ariadne db migrate  (database: {db_path})"
    if not db_path.exists():  # sqlite3.connect would silently create an empty file
        raise SchemaMissingError(f"Database {db_path} not found. {hint}")
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")    # off by default in SQLite; ownership rules depend on it
    conn.execute("PRAGMA busy_timeout = 5000")  # wait instead of failing when another writer holds the lock
    conn.execute("PRAGMA journal_mode = WAL")   # readers don't block the writer
    version = _version(conn)
    if version == 0:
        conn.close()
        raise SchemaMissingError(f"Database {db_path} has no schema. {hint}")
    if version < LATEST_VERSION:
        conn.close()
        raise SchemaMissingError(f"Database {db_path} is at schema {version}, code needs {LATEST_VERSION}. {hint}")
    return conn
