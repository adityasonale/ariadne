"""Incremental, owner-aware ingestion: discover files, skip unchanged ones, parse the rest, record everything.

Each run ingests one folder for one owner, optionally through a delegate (e.g. karen acting for mom).

Skip rules, cheapest first:
  1. owner's live document ok, same size + mtime, blob parsed by the current parser -> skip without reading
  2. content hash unchanged (file only touched/copied)                              -> update metadata, skip
  3. content already parsed by the current parser (any owner's copy)                -> link to that blob, no parse
Otherwise the file is parsed. Failures are recorded and retried on the next run.
Documents of this owner under the folder whose file has disappeared are marked deleted (folder runs only;
a run over named `files` touches nothing else).
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from src.config import IngestionConfig
from src.db import connect
from src.ingestion import records
from src.ingestion.base import Parser
from src.ingestion.cache import ParseCache
from src.models import Document
from src.users import User, audit, get_user, require_can_act_for

log = logging.getLogger(__name__)

_HASH_BLOCK = 1 << 20  # 1 MiB
_BLOB_METADATA_KEYS = ("format", "pages", "parser")

Visibility = Literal["private", "household"]


@dataclass
class IngestReport:
    parsed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    reused: list[str] = field(default_factory=list)       # content already parsed (dedup), linked to its blob
    failed: dict[str, str] = field(default_factory=dict)  # path -> error
    unsupported: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    document_ids: dict[str, str] = field(default_factory=dict)  # path -> documents.id, for every file recorded
    parse_seconds: float = 0.0
    total_seconds: float = 0.0

    def summary(self) -> str:
        return (
            f"parsed={len(self.parsed)} skipped={len(self.skipped)} reused={len(self.reused)} "
            f"failed={len(self.failed)} unsupported={len(self.unsupported)} deleted={len(self.deleted)} "
            f"parse_time={self.parse_seconds:.1f}s total={self.total_seconds:.1f}s"
        )


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(_HASH_BLOCK):
            h.update(block)
    return h.hexdigest()


def discover(data_dir: Path) -> list[Path]:
    return sorted(p for p in data_dir.rglob("*") if p.is_file() and not p.name.startswith("."))


def ingest(
    config: IngestionConfig,
    owner: str,
    ingested_by: str | None = None,
    visibility: Visibility | None = None,
    parser: Parser | None = None,
    force: bool = False,
    files: list[str] | None = None,
) -> IngestReport:
    """Ingest everything under `config.data_dir` as documents owned by `owner`.

    owner / ingested_by: user name or id; ingested_by defaults to owner and needs a delegation otherwise.
    visibility: for new documents (default 'private'); when given, also applied to existing ones.
    force: re-parse every file.
    files: only these paths (relative to data_dir); files that no longer exist are skipped, and documents
        missing from the folder are left alone.
    """
    if parser is None:
        from src.ingestion.docling_parser import DoclingParser

        parser = DoclingParser(config)

    start = time.perf_counter()
    with closing(connect(config.db_path)) as conn:
        owner_u = get_user(conn, owner)
        actor = get_user(conn, ingested_by or owner)
        require_can_act_for(conn, actor, owner_u)
        run = _Run(conn, ParseCache(config.parsed_dir), parser, owner_u, actor, visibility, force)
        if files is None:
            run.ingest_dir(config.data_dir.resolve())
        else:
            run.ingest_files(config.data_dir.resolve(), files)
    run.report.total_seconds = time.perf_counter() - start
    return run.report


class _Run:
    def __init__(
        self, conn: sqlite3.Connection, cache: ParseCache, parser: Parser,
        owner: User, actor: User, visibility: Visibility | None, force: bool,
    ):
        self.conn, self.cache, self.parser = conn, cache, parser
        self.owner, self.actor, self.visibility, self.force = owner, actor, visibility, force
        self.fingerprint = parser.fingerprint
        self.report = IngestReport()

    def ingest_dir(self, data_dir: Path) -> None:
        seen: set[str] = set()
        for path in discover(data_dir):
            if not self.parser.supports(path):
                log.warning("Unsupported file type, skipping: %s", path.name)
                self.report.unsupported.append(str(path))
                continue
            seen.add(str(path))
            self._ingest_file(path)
        self._mark_missing_deleted(data_dir, seen)

    def ingest_files(self, data_dir: Path, files: list[str]) -> None:
        for name in files:
            path = (data_dir / name).resolve()
            if not path.is_relative_to(data_dir):
                raise ValueError(f"file outside the data directory: {name}")
            if not path.is_file():   # removed since the job was queued (e.g. the document was deleted)
                log.info("File gone, skipping: %s", name)
                continue
            if not self.parser.supports(path):
                self.report.unsupported.append(str(path))
                continue
            self._ingest_file(path)

    def _blob_is_current(self, content_hash: str | None) -> bool:
        if not content_hash:
            return False
        blob = records.get_blob(self.conn, content_hash)
        return blob is not None and blob["parser"] == self.fingerprint and self.cache.has(content_hash)

    def _ingest_file(self, path: Path) -> None:
        key, st = str(path), path.stat()
        doc = records.live_document(self.conn, self.owner.id, key)
        doc_current = (
            not self.force and doc is not None and doc["status"] == "ok" and self._blob_is_current(doc["content_hash"])
        )

        if doc_current and doc["source_size"] == st.st_size and doc["source_mtime_ns"] == st.st_mtime_ns:  # rule 1
            self._skip(doc, key, st, touch=bool(self.visibility and self.visibility != doc["visibility"]))
            return

        content_hash = file_hash(path)
        if doc_current and doc["content_hash"] == content_hash:  # rule 2
            self._skip(doc, key, st, touch=True)
            return

        if not self.force and self._blob_is_current(content_hash):  # rule 3
            with self.conn:
                self._save_ok(doc, path, st, content_hash, detail={"reused": True})
            self.report.reused.append(key)
            return

        t0 = time.perf_counter()
        try:
            result = self.parser.parse(path, content_hash)
        except Exception as e:  # one bad file must not stop the run
            log.exception("Failed to parse %s", path.name)
            error = f"{type(e).__name__}: {e}"
            with self.conn:
                doc_id = records.save_document(
                    self.conn, doc, owner_id=self.owner.id, ingested_by=self.actor.id, file_name=path.name,
                    source_uri=key, size=st.st_size, mtime_ns=st.st_mtime_ns, status="failed",
                    visibility=self.visibility, error=error,
                )
                audit(self.conn, self.actor.id, self.owner.id, "document.ingest_failed",
                      "document", doc_id, {"error": error})
            self.report.failed[key] = str(e)
            self.report.document_ids[key] = doc_id
            return
        elapsed = time.perf_counter() - t0

        parsed = result.document
        blob_doc = parsed.model_copy(update={  # blob-level: strip anything owner- or path-specific
            "doc_id": content_hash,
            "source": "",
            "metadata": {k: parsed.metadata.get(k) for k in _BLOB_METADATA_KEYS},
        })
        self.cache.save(blob_doc, result.native)  # file first, so a blob row never points at a missing parse
        with self.conn:
            records.upsert_blob(self.conn, content_hash, st.st_size, self.fingerprint,
                                parsed.metadata.get("pages"), len(parsed.text), elapsed)
            self._save_ok(doc, path, st, content_hash, detail={"parse_seconds": elapsed})
        self.report.parsed.append(key)
        self.report.parse_seconds += elapsed
        log.info("Parsed %s in %.2fs (%d chars)", path.name, elapsed, len(parsed.text))

    def _skip(self, doc: sqlite3.Row, key: str, st, touch: bool) -> None:
        """Keep the existing document; `touch` refreshes its size/mtime (and visibility, if given)."""
        if touch:
            with self.conn:
                records.touch_document(self.conn, doc["id"], st.st_size, st.st_mtime_ns, self.visibility)
        self.report.skipped.append(key)
        self.report.document_ids[key] = doc["id"]

    def _save_ok(self, doc, path: Path, st, content_hash: str, detail: dict) -> None:
        doc_id = records.save_document(
            self.conn, doc, owner_id=self.owner.id, ingested_by=self.actor.id, file_name=path.name,
            source_uri=str(path), size=st.st_size, mtime_ns=st.st_mtime_ns, status="ok",
            content_hash=content_hash, visibility=self.visibility,
        )
        audit(self.conn, self.actor.id, self.owner.id, "document.ingest", "document", doc_id,
              {"content_hash": content_hash, **detail})
        self.report.document_ids[str(path)] = doc_id

    def _mark_missing_deleted(self, data_dir: Path, seen: set[str]) -> None:
        for doc in records.live_documents(self.conn, self.owner.id):
            uri = doc["source_uri"]
            if uri not in seen and Path(uri).is_relative_to(data_dir):
                with self.conn:
                    records.mark_deleted(self.conn, doc["id"])
                    audit(self.conn, self.actor.id, self.owner.id, "document.delete", "document", doc["id"],
                          {"reason": "source file missing"})
                self.report.deleted.append(uri)


def load_documents(config: IngestionConfig, viewer: str) -> Iterator[Document]:
    """Yield the documents `viewer` may read (own + household), once per distinct content.

    When the viewer's own document and a household one share content, the viewer's own is yielded.
    """
    cache = ParseCache(config.parsed_dir)
    with closing(connect(config.db_path)) as conn:
        viewer_u = get_user(conn, viewer)
        if not viewer_u.active:
            raise PermissionError("User is disabled")
        rows = records.visible_documents(conn, viewer_u.id)
    seen: set[str] = set()
    for row in rows:
        h = row["content_hash"]
        if h in seen or not cache.has(h):
            continue
        seen.add(h)
        blob = cache.load(h)
        yield Document(
            doc_id=row["id"],
            source=row["source_uri"],
            text=blob.text,
            metadata={
                **blob.metadata,
                "file_name": row["file_name"],
                "owner_id": row["owner_id"],
                "visibility": row["visibility"],
                "content_hash": h,
            },
        )
