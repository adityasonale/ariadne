"""Public surface of the store package. Everything outside src/store talks to the vector store through here.

The store thinks in documents and chunks, not points: callers hand it a document's chunks with their vectors,
and search returns RetrievedChunks the viewer is allowed to see (own documents + household ones).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from qdrant_client import models

from src.config import QdrantConfig
from src.models import Chunk, RetrievedChunk
from src.store.qdrant_store import DENSE, SPARSE, QdrantStore, point_id

__all__ = ["SparseLike", "StoredDocument", "VectorStore", "create_store"]


class SparseLike(Protocol):
    indices: list[int]
    values: list[float]


@dataclass(frozen=True)
class StoredDocument:
    """The owning document's fields that every chunk carries (for filtering and display)."""

    document_id: str
    content_hash: str
    owner_id: str
    visibility: str
    file_name: str
    source: str


class VectorStore:
    def __init__(self, config: QdrantConfig, client: Any = None):
        self._q = QdrantStore(config, client)

    def ensure_collection(self, dim: int) -> bool:
        """Create the collection if missing. Returns True when it was created (i.e. it is empty)."""
        return self._q.ensure_collection(dim)

    def put_document(
        self, doc: StoredDocument, chunks: list[Chunk], dense: list[list[float]], sparse: list[SparseLike]
    ) -> None:
        """Replace everything stored for `doc` with these chunks."""
        if not (len(chunks) == len(dense) == len(sparse)):
            raise ValueError("chunks, dense and sparse must have the same length")
        self._q.delete_document(doc.document_id)
        self._q.upsert([
            models.PointStruct(
                id=point_id(doc.document_id, c.index),
                vector={DENSE: d, SPARSE: models.SparseVector(indices=list(s.indices), values=list(s.values))},
                payload=_payload(doc, c),
            )
            for c, d, s in zip(chunks, dense, sparse)
        ])

    def copy_document(self, source_document_id: str, doc: StoredDocument) -> int:
        """Store `doc` by copying the chunks and vectors of another document with the same content.
        Returns the number of chunks copied (0 if the source has none)."""
        points = []
        for r in self._q.scroll_document(source_document_id, with_vectors=True):
            chunk = _chunk(r.payload or {})
            points.append(models.PointStruct(id=point_id(doc.document_id, chunk.index), vector=r.vector,
                                             payload=_payload(doc, chunk)))
        self._q.delete_document(doc.document_id)
        self._q.upsert(points)
        return len(points)

    def delete_document(self, document_id: str) -> None:
        self._q.delete_document(document_id)

    def set_visibility(self, document_id: str, visibility: str) -> None:
        self._q.set_payload(document_id, {"visibility": visibility})

    def search(
        self, dense: list[float], sparse: SparseLike, viewer_id: str, limit: int, candidates: int
    ) -> list[RetrievedChunk]:
        """Hybrid search (dense + sparse, fused with RRF) over what `viewer_id` may see."""
        hits = self._q.hybrid_search(
            dense, models.SparseVector(indices=list(sparse.indices), values=list(sparse.values)),
            viewer_id, limit, candidates,
        )
        return [RetrievedChunk(chunk=_chunk(h.payload or {}), score=h.score) for h in hits]

    def count(self) -> int:
        return self._q.count()

    def healthy(self) -> bool:
        return self._q.healthy()


def create_store(config: QdrantConfig) -> VectorStore:
    return VectorStore(config)


def _payload(doc: StoredDocument, c: Chunk) -> dict[str, Any]:
    return {
        "document_id": doc.document_id, "content_hash": doc.content_hash, "owner_id": doc.owner_id,
        "visibility": doc.visibility, "file_name": doc.file_name, "source": doc.source,
        "chunk_index": c.index, "text": c.text, "page": c.page, "section": c.section,
    }


def _chunk(p: dict[str, Any]) -> Chunk:
    return Chunk(
        chunk_id=f"{p['document_id']}:{p['chunk_index']}", doc_id=p["document_id"], index=p["chunk_index"],
        text=p["text"], page=p.get("page"), section=p.get("section"),
        metadata={k: p.get(k) for k in ("file_name", "source", "owner_id", "visibility", "content_hash")},
    )
