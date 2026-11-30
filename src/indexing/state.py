"""The `index_state` table: which documents are in the vector store, with which content and settings.
Callers own the transaction (`with conn:`)."""

from __future__ import annotations

import sqlite3


def all_states(conn: sqlite3.Connection) -> dict[str, sqlite3.Row]:
    return {r["document_id"]: r for r in conn.execute("SELECT * FROM index_state").fetchall()}


def find_donor(conn: sqlite3.Connection, content_hash: str, fingerprint: str, exclude: str) -> str | None:
    row = conn.execute(
        "SELECT document_id FROM index_state WHERE content_hash = ? AND fingerprint = ? AND document_id <> ? "
        "AND n_chunks > 0 LIMIT 1",
        (content_hash, fingerprint, exclude),
    ).fetchone()
    return row["document_id"] if row else None


def record(conn: sqlite3.Connection, document_id: str, content_hash: str, fingerprint: str,
           visibility: str, n_chunks: int) -> None:
    conn.execute(
        """INSERT INTO index_state (document_id, content_hash, fingerprint, visibility, n_chunks)
           VALUES (?, ?, ?, ?, ?)
           ON CONFLICT (document_id) DO UPDATE SET content_hash = excluded.content_hash,
             fingerprint = excluded.fingerprint, visibility = excluded.visibility, n_chunks = excluded.n_chunks,
             indexed_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')""",
        (document_id, content_hash, fingerprint, visibility, n_chunks),
    )


def set_visibility(conn: sqlite3.Connection, document_id: str, visibility: str) -> None:
    conn.execute("UPDATE index_state SET visibility = ? WHERE document_id = ?", (visibility, document_id))


def remove(conn: sqlite3.Connection, document_id: str) -> None:
    conn.execute("DELETE FROM index_state WHERE document_id = ?", (document_id,))


def clear(conn: sqlite3.Connection) -> None:
    conn.execute("DELETE FROM index_state")
