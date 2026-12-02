"""Reads and writes of the `blobs` and `documents` tables used by ingestion.

Callers own the transaction (`with conn:`); these functions don't commit.
"""

from __future__ import annotations

import json
import sqlite3
import uuid

from src.db import NOW


# --- blobs -----------------------------------------------------------------

def get_blob(conn: sqlite3.Connection, content_hash: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM blobs WHERE content_hash = ?", (content_hash,)).fetchone()


def upsert_blob(
    conn: sqlite3.Connection, content_hash: str, size_bytes: int, parser: str,
    pages: int | None, n_chars: int, parse_seconds: float,
) -> None:
    # ON CONFLICT ... UPDATE, not INSERT OR REPLACE: REPLACE deletes the row first, which documents' FK forbids.
    conn.execute(
        f"""INSERT INTO blobs (content_hash, size_bytes, parser, pages, n_chars, parse_seconds)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT (content_hash) DO UPDATE SET
              size_bytes = excluded.size_bytes, parser = excluded.parser, pages = excluded.pages,
              n_chars = excluded.n_chars, parse_seconds = excluded.parse_seconds, parsed_at = {NOW}""",
        (content_hash, size_bytes, parser, pages, n_chars, parse_seconds),
    )


# --- documents -------------------------------------------------------------

def live_document(conn: sqlite3.Connection, owner_id: str, source_uri: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM documents WHERE owner_id = ? AND source_uri = ? AND status <> 'deleted'", (owner_id, source_uri)
    ).fetchone()


def live_documents(conn: sqlite3.Connection, owner_id: str) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM documents WHERE owner_id = ? AND status <> 'deleted' ORDER BY source_uri", (owner_id,)
    ).fetchall()


def visible_documents(conn: sqlite3.Connection, viewer_id: str) -> list[sqlite3.Row]:
    """ok documents the viewer may read: their own plus household ones. Own documents first."""
    return conn.execute(
        """SELECT * FROM documents
           WHERE status = 'ok' AND (owner_id = :v OR visibility = 'household')
           ORDER BY (owner_id = :v) DESC, created_at, id""",
        {"v": viewer_id},
    ).fetchall()


def ok_documents(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Every owner's usable documents."""
    return conn.execute("SELECT * FROM documents WHERE status = 'ok' ORDER BY created_at, id").fetchall()


def listable_documents(conn: sqlite3.Connection, viewer_id: str) -> list[sqlite3.Row]:
    """The viewer's own live documents (any status) plus household ones that are ok."""
    return conn.execute(
        """SELECT * FROM documents
           WHERE (owner_id = :v AND status <> 'deleted') OR (visibility = 'household' AND status = 'ok')
           ORDER BY (owner_id = :v) DESC, file_name, id""",
        {"v": viewer_id},
    ).fetchall()


def save_document(
    conn: sqlite3.Connection, existing: sqlite3.Row | None, *, owner_id: str, ingested_by: str,
    file_name: str, source_uri: str, size: int, mtime_ns: int, status: str,
    content_hash: str | None = None, visibility: str | None = None, error: str | None = None,
) -> str:
    """Insert a document or update the existing live one; returns its id.

    On failure the previous content_hash is kept (status alone says it's not usable).
    """
    if existing is None:
        doc_id = str(uuid.uuid4())
        conn.execute(
            """INSERT INTO documents (id, owner_id, ingested_by, content_hash, file_name, source_uri,
                                      source_size, source_mtime_ns, visibility, status, error)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (doc_id, owner_id, ingested_by, content_hash, file_name, source_uri,
             size, mtime_ns, visibility or "private", status, error),
        )
        return doc_id
    conn.execute(
        """UPDATE documents SET ingested_by = ?, content_hash = COALESCE(?, content_hash), file_name = ?,
                  source_size = ?, source_mtime_ns = ?, visibility = COALESCE(?, visibility),
                  status = ?, error = ?
           WHERE id = ?""",
        (ingested_by, content_hash, file_name, size, mtime_ns, visibility, status, error, existing["id"]),
    )
    return existing["id"]


def touch_document(
    conn: sqlite3.Connection, doc_id: str, size: int, mtime_ns: int, visibility: str | None
) -> None:
    conn.execute(
        "UPDATE documents SET source_size = ?, source_mtime_ns = ?, visibility = COALESCE(?, visibility) WHERE id = ?",
        (size, mtime_ns, visibility, doc_id),
    )


def mark_deleted(conn: sqlite3.Connection, doc_id: str) -> None:
    conn.execute(f"UPDATE documents SET status = 'deleted', deleted_at = {NOW} WHERE id = ?", (doc_id,))



def get_document(conn: sqlite3.Connection, doc_id: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()


def set_visibility(conn: sqlite3.Connection, doc_id: str, visibility: str) -> None:
    conn.execute("UPDATE documents SET visibility = ? WHERE id = ?", (visibility, doc_id))


def readable_ids(conn: sqlite3.Connection, viewer_id: str, doc_ids: list[str]) -> set[str]:
    """Those of `doc_ids` the viewer may read right now: ok, and their own or household."""
    rows = conn.execute(
        """SELECT id FROM documents
           WHERE id IN (SELECT value FROM json_each(?))
             AND status = 'ok' AND (owner_id = ? OR visibility = 'household')""",
        (json.dumps(doc_ids), viewer_id),
    ).fetchall()
    return {r["id"] for r in rows}
