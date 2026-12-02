"""Public surface of the ingestion package. Everything outside src/ingestion talks to ingestion through here.

Write side: `ingest` parses a folder (or named files) for an owner (incremental, deduplicated, audited);
`save_upload`, `delete_document` and `set_visibility` change single documents for their owner (see manage.py).
Read side: document records and parsed content, so other stages never touch ingestion's tables or cache.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from typing import BinaryIO

from src.config import IngestionConfig
from src.db import connect
from src.ingestion import manage, records
from src.ingestion.base import ParseResult, Parser
from src.ingestion.cache import ParseCache
from src.ingestion.manage import SourceFileError, UnsupportedFileType, UploadTooLarge, upload_dir
from src.ingestion.pipeline import IngestReport, ingest, load_documents
from src.users import get_user

__all__ = [
    "DocumentRecord", "IngestReport", "ParseResult", "Parser",
    "SourceFileError", "UnsupportedFileType", "UploadTooLarge",
    "delete_document", "ingest", "list_indexable_documents", "list_visible_documents", "load_documents",
    "load_parsed", "readable_document_ids", "save_upload", "set_visibility", "upload_dir",
]


@dataclass(frozen=True)
class DocumentRecord:
    """One owner's document, without its content."""

    id: str
    owner_id: str
    ingested_by: str
    file_name: str
    source_uri: str
    content_hash: str | None
    visibility: str
    status: str
    error: str | None
    created_at: str
    updated_at: str

    @classmethod
    def _from_row(cls, row: sqlite3.Row) -> DocumentRecord:
        return cls(**{f: row[f] for f in cls.__dataclass_fields__})


def list_indexable_documents(config: IngestionConfig) -> list[DocumentRecord]:
    """Every owner's successfully parsed documents: what the vector index should contain."""
    with closing(connect(config.db_path)) as conn:
        return [DocumentRecord._from_row(r) for r in records.ok_documents(conn)]


def list_visible_documents(config: IngestionConfig, viewer: str) -> list[DocumentRecord]:
    """What `viewer` (name or id) may list: their own live documents in any status, plus household ones."""
    with closing(connect(config.db_path)) as conn:
        viewer_u = get_user(conn, viewer)
        return [DocumentRecord._from_row(r) for r in records.listable_documents(conn, viewer_u.id)]


def load_parsed(config: IngestionConfig, content_hash: str) -> ParseResult:
    """Parsed content for a document's content_hash. Raises FileNotFoundError if it isn't cached.

    Blob-level: `document.doc_id` is the content hash, and it carries no owner or path."""
    cache = ParseCache(config.parsed_dir)
    if not cache.has(content_hash):
        raise FileNotFoundError(f"No parse cached for {content_hash}")
    return ParseResult(cache.load(content_hash), cache.load_native(content_hash))


def readable_document_ids(conn: sqlite3.Connection, viewer_id: str, document_ids: list[str]) -> set[str]:
    """Those of `document_ids` the viewer may read right now (ok; own or household). The documents table is
    authoritative; the vector index may lag behind a deletion or visibility change until its next sync."""
    return records.readable_ids(conn, viewer_id, document_ids) if document_ids else set()


def save_upload(config: IngestionConfig, owner: str, ingested_by: str | None, file_name: str, data: BinaryIO,
                visibility: str | None = None, replace: bool = False,
                max_bytes: int | None = None) -> DocumentRecord:
    """Store an uploaded file under upload_dir(config, owner id) as a `pending` document; queue
    `ingest(config with data_dir=upload_dir(...), owner, files=[record.file_name])` to parse it.

    Raises ValueError (bad name), UnsupportedFileType, UploadTooLarge, FileExistsError (same name, no `replace`),
    SourceFileError (couldn't write), LookupError / PermissionError (users, authority)."""
    return DocumentRecord._from_row(
        manage.save_upload(config, owner, ingested_by, file_name, data, visibility, replace, max_bytes))


def delete_document(config: IngestionConfig, document_id: str, owner: str,
                    acted_by: str | None = None) -> tuple[DocumentRecord, bool]:
    """Delete `owner`'s document; also removes its source file under data_dir/uploads_dir. Returns the record and
    whether the file was removed. LookupError: no such document for owner; PermissionError: not theirs, or no
    authority; SourceFileError: the file couldn't be removed (nothing changed)."""
    row, removed = manage.delete_document(config, document_id, owner, acted_by)
    return DocumentRecord._from_row(row), removed


def set_visibility(config: IngestionConfig, document_id: str, visibility: str, owner: str,
                   acted_by: str | None = None) -> DocumentRecord:
    """Make `owner`'s document private or household. Errors as for delete_document, plus ValueError."""
    return DocumentRecord._from_row(manage.set_visibility(config, document_id, visibility, owner, acted_by))
