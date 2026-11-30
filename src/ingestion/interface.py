"""Public surface of the ingestion package. Everything outside src/ingestion talks to ingestion through here.

Write side: `ingest` parses a folder for an owner (incremental, deduplicated, audited).
Read side: document records and parsed content, so other stages never touch ingestion's tables or cache.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from typing import Any

from src.config import IngestionConfig
from src.db import connect
from src.ingestion import records
from src.ingestion.base import ParseResult, Parser
from src.ingestion.cache import ParseCache
from src.ingestion.pipeline import IngestReport, ingest, load_documents
from src.models import Document
from src.users import get_user

__all__ = [
    "DocumentRecord", "IngestReport", "ParseResult", "ParsedContent", "Parser",
    "ingest", "list_indexable_documents", "list_visible_documents", "load_documents", "load_parsed",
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


@dataclass
class ParsedContent:
    """Parsed content of one blob. `document.doc_id` is the content hash; it carries no owner or path."""

    document: Document
    native: dict[str, Any] | None     # parser's structured output (DoclingDocument dict), if any


def list_indexable_documents(config: IngestionConfig) -> list[DocumentRecord]:
    """Every owner's successfully parsed documents: what the vector index should contain."""
    with closing(connect(config.db_path)) as conn:
        return [DocumentRecord._from_row(r) for r in records.ok_documents(conn)]


def list_visible_documents(config: IngestionConfig, viewer: str) -> list[DocumentRecord]:
    """What `viewer` (name or id) may list: their own live documents in any status, plus household ones."""
    with closing(connect(config.db_path)) as conn:
        viewer_u = get_user(conn, viewer)
        return [DocumentRecord._from_row(r) for r in records.listable_documents(conn, viewer_u.id)]


def load_parsed(config: IngestionConfig, content_hash: str) -> ParsedContent:
    """Parsed content for a document's content_hash. Raises FileNotFoundError if it isn't cached."""
    cache = ParseCache(config.parsed_dir)
    if not cache.has(content_hash):
        raise FileNotFoundError(f"No parse cached for {content_hash}")
    return ParsedContent(cache.load(content_hash), cache.load_native(content_hash))
