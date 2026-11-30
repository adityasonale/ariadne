"""Public surface of the indexing package. Everything outside src/indexing talks to indexing through here.

`Indexer.sync()` makes the vector store match the ingested documents, incrementally:
  - unchanged documents are skipped; a visibility change only updates the stored payload;
  - content already embedded for another document (same content hash, same settings) is copied, not re-embedded;
  - new or changed documents are chunked and embedded;
  - documents no longer ingested (deleted, failed, re-owned) are removed.
Chunker or embedder setting changes alter the fingerprint, which re-indexes everything.
"""

from __future__ import annotations

import logging
import threading
import time
from contextlib import closing
from dataclasses import dataclass, field

from src.chunking import Chunker
from src.config import IngestionConfig, Settings
from src.db import connect
from src.embedding import Embedder
from src.indexing import state
from src.ingestion import DocumentRecord, list_indexable_documents, load_parsed
from src.store import StoredDocument, VectorStore

__all__ = ["IndexReport", "Indexer", "create_indexer"]

log = logging.getLogger(__name__)


@dataclass
class IndexReport:
    embedded: list[str] = field(default_factory=list)     # document ids chunked + embedded
    copied: list[str] = field(default_factory=list)       # vectors reused from a same-content document
    updated: list[str] = field(default_factory=list)      # payload-only change (visibility)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)  # document id -> error
    chunks: int = 0                                       # chunks embedded this run
    total_seconds: float = 0.0

    def summary(self) -> str:
        return (
            f"embedded={len(self.embedded)} copied={len(self.copied)} updated={len(self.updated)} "
            f"unchanged={len(self.unchanged)} removed={len(self.removed)} failed={len(self.failed)} "
            f"chunks={self.chunks} total={self.total_seconds:.1f}s"
        )


class Indexer:
    def __init__(self, ingestion: IngestionConfig, chunker: Chunker, embedder: Embedder, store: VectorStore):
        self.ingestion, self.chunker, self.embedder, self.store = ingestion, chunker, embedder, store
        self._lock = threading.Lock()   # one sync at a time (API worker and CLI may both call it)

    @property
    def fingerprint(self) -> str:
        return f"{self.chunker.fingerprint}|{self.embedder.fingerprint}"

    def sync(self) -> IndexReport:
        with self._lock:
            return self._sync()

    def _sync(self) -> IndexReport:
        start = time.perf_counter()
        report = IndexReport()
        fingerprint = self.fingerprint
        created = self.store.ensure_collection(self.embedder.dim)
        documents = list_indexable_documents(self.ingestion)

        with closing(connect(self.ingestion.db_path)) as conn:
            if created:   # a fresh collection holds nothing, whatever index_state says
                with conn:
                    state.clear(conn)
            states = state.all_states(conn)

            live = {d.id for d in documents}
            for doc_id in sorted(set(states) - live):
                self.store.delete_document(doc_id)
                with conn:
                    state.remove(conn, doc_id)
                report.removed.append(doc_id)

            for doc in documents:
                try:
                    self._index_one(conn, doc, states.get(doc.id), fingerprint, report)
                except Exception as e:  # one bad document must not stop the run
                    log.exception("Failed to index %s (%s)", doc.file_name, doc.id)
                    report.failed[doc.id] = f"{type(e).__name__}: {e}"

        report.total_seconds = time.perf_counter() - start
        return report

    def _index_one(self, conn, doc: DocumentRecord, current, fingerprint: str, report: IndexReport) -> None:
        assert doc.content_hash is not None  # status 'ok' guarantees it
        if current is not None and current["content_hash"] == doc.content_hash \
                and current["fingerprint"] == fingerprint:
            if current["visibility"] != doc.visibility:
                self.store.set_visibility(doc.id, doc.visibility)
                with conn:
                    state.set_visibility(conn, doc.id, doc.visibility)
                report.updated.append(doc.id)
            else:
                report.unchanged.append(doc.id)
            return

        stored = StoredDocument(document_id=doc.id, content_hash=doc.content_hash, owner_id=doc.owner_id,
                                visibility=doc.visibility, file_name=doc.file_name, source=doc.source_uri)

        donor = state.find_donor(conn, doc.content_hash, fingerprint, exclude=doc.id)
        if donor is not None:
            n = self.store.copy_document(donor, stored)
            if n > 0:
                with conn:
                    state.record(conn, doc.id, doc.content_hash, fingerprint, doc.visibility, n)
                report.copied.append(doc.id)
                return

        parsed = load_parsed(self.ingestion, doc.content_hash)
        chunks = self.chunker.chunk(parsed.document, parsed.native)
        texts = [c.embed_text for c in chunks]
        dense = self.embedder.embed_documents(texts)
        sparse = self.embedder.sparse_documents(texts)
        self.store.put_document(stored, chunks, dense, sparse)
        with conn:
            state.record(conn, doc.id, doc.content_hash, fingerprint, doc.visibility, len(chunks))
        report.embedded.append(doc.id)
        report.chunks += len(chunks)
        log.info("Indexed %s: %d chunks", doc.file_name, len(chunks))


def create_indexer(settings: Settings, embedder: Embedder | None = None, store: VectorStore | None = None) -> Indexer:
    """Production wiring. Pass `embedder`/`store` to share them with retrieval (one model in memory)."""
    from src.chunking import create_chunker
    from src.embedding import create_embedder
    from src.store import create_store

    return Indexer(
        settings.ingestion,
        create_chunker(settings.chunking, settings.embedding.model),
        embedder or create_embedder(settings.embedding),
        store or create_store(settings.qdrant),
    )
