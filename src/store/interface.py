"""Public surface of the store package. Everything outside src/store talks to the vector store through here.

The store thinks in documents and chunks, not points: callers hand it a document's chunks with their vectors,
and search returns RetrievedChunks the viewer is allowed to see (own documents + household ones).

Qdrant layout: one point per chunk, named dense + sparse vectors, payload carrying the owning document's
access fields so search can filter by viewer.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol

from qdrant_client import QdrantClient, models

from src.config import QdrantConfig
from src.models import Chunk, RetrievedChunk

__all__ = ["SparseLike", "StoredDocument", "VectorStore", "create_store"]

log = logging.getLogger(__name__)

DENSE, SPARSE = "dense", "sparse"
_POINT_NS = uuid.UUID("6b1f8a52-3c0e-4f7e-9a51-2f4d1c9e7b10")
_KEYWORD_FIELDS = ("document_id", "owner_id", "visibility", "content_hash")
_BATCH = 128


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
    def __init__(self, config: QdrantConfig, client: QdrantClient | None = None):
        self.collection = config.collection
        self.client = client or _make_client(config)

    def ensure_collection(self, dim: int) -> bool:
        """Create the collection if missing. Returns True when it was created (i.e. it is empty)."""
        if self.client.collection_exists(self.collection):
            vectors = self.client.get_collection(self.collection).config.params.vectors
            existing = vectors[DENSE].size if isinstance(vectors, dict) and DENSE in vectors else None
            if existing != dim:
                raise RuntimeError(
                    f"Collection '{self.collection}' holds {existing}-dim vectors but the embedder makes {dim}-dim "
                    "ones. Use a new qdrant.collection (ARIADNE_QDRANT__COLLECTION) or delete the old collection."
                )
            return False
        log.info("Creating Qdrant collection %s (dim=%d)", self.collection, dim)
        self.client.create_collection(
            self.collection,
            vectors_config={DENSE: models.VectorParams(size=dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        for field in _KEYWORD_FIELDS:
            self.client.create_payload_index(self.collection, field, models.PayloadSchemaType.KEYWORD)
        return True

    def put_document(
        self, doc: StoredDocument, chunks: list[Chunk], dense: list[list[float]], sparse: list[SparseLike]
    ) -> None:
        """Replace everything stored for `doc` with these chunks."""
        if not (len(chunks) == len(dense) == len(sparse)):
            raise ValueError("chunks, dense and sparse must have the same length")
        self._replace(doc.document_id, [
            models.PointStruct(id=_point_id(doc.document_id, c.index),
                               vector={DENSE: d, SPARSE: _sparse(s)}, payload=_payload(doc, c))
            for c, d, s in zip(chunks, dense, sparse)
        ])

    def copy_document(self, source_document_id: str, doc: StoredDocument) -> int:
        """Store `doc` by copying the chunks and vectors of another document with the same content.
        Returns the number of chunks copied (0 if the source has none)."""
        points = []
        for r in self._scroll_document(source_document_id):
            chunk = _chunk(r.payload or {})
            points.append(models.PointStruct(id=_point_id(doc.document_id, chunk.index), vector=r.vector,
                                             payload=_payload(doc, chunk)))
        self._replace(doc.document_id, points)
        return len(points)

    def delete_document(self, document_id: str) -> None:
        self.client.delete(self.collection, points_selector=models.FilterSelector(filter=_document_filter(document_id)),
                           wait=True)

    def set_visibility(self, document_id: str, visibility: str) -> None:
        self.client.set_payload(self.collection, payload={"visibility": visibility},
                                points=_document_filter(document_id), wait=True)

    def search(
        self, dense: list[float], sparse: SparseLike, viewer_id: str, limit: int, candidates: int
    ) -> list[RetrievedChunk]:
        """Hybrid search (dense + sparse, fused with RRF) over what `viewer_id` may see."""
        f = _viewer_filter(viewer_id)
        prefetch = [models.Prefetch(query=dense, using=DENSE, limit=candidates, filter=f)]
        if sparse.indices:   # a query of only stopwords has no sparse terms
            prefetch.append(models.Prefetch(query=_sparse(sparse), using=SPARSE, limit=candidates, filter=f))
        hits = self.client.query_points(
            self.collection, prefetch=prefetch, query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit, with_payload=True,
        ).points
        return [RetrievedChunk(chunk=_chunk(h.payload or {}), score=h.score) for h in hits]

    def count(self) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        return self.client.count(self.collection, exact=True).count

    def healthy(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception:  # noqa: BLE001 - any failure means unreachable
            return False

    def _replace(self, document_id: str, points: list[models.PointStruct]) -> None:
        self.delete_document(document_id)
        for i in range(0, len(points), _BATCH):
            self.client.upsert(self.collection, points=points[i:i + _BATCH], wait=True)

    def _scroll_document(self, document_id: str) -> Iterator[models.Record]:
        offset = None
        while True:
            records, offset = self.client.scroll(
                self.collection, scroll_filter=_document_filter(document_id), limit=256,
                with_payload=True, with_vectors=True, offset=offset,
            )
            yield from records
            if offset is None:
                return


def create_store(config: QdrantConfig) -> VectorStore:
    return VectorStore(config)


def _make_client(config: QdrantConfig) -> QdrantClient:
    if config.url == ":memory:":
        return QdrantClient(location=":memory:")
    if config.url.startswith(("http://", "https://")):
        return QdrantClient(url=config.url, timeout=int(config.timeout_s))
    return QdrantClient(path=config.url)   # embedded, on-disk


def _point_id(document_id: str, index: int) -> str:
    return str(uuid.uuid5(_POINT_NS, f"{document_id}:{index}"))


def _sparse(s: SparseLike) -> models.SparseVector:
    return models.SparseVector(indices=list(s.indices), values=list(s.values))


def _match(key: str, value: str) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def _document_filter(document_id: str) -> models.Filter:
    return models.Filter(must=[_match("document_id", document_id)])


def _viewer_filter(viewer_id: str) -> models.Filter:
    """Own documents, plus everyone's household documents."""
    return models.Filter(should=[_match("owner_id", viewer_id), _match("visibility", "household")])


def _payload(doc: StoredDocument, c: Chunk) -> dict[str, Any]:
    return {
        "document_id": doc.document_id, "content_hash": doc.content_hash, "owner_id": doc.owner_id,
        "visibility": doc.visibility, "file_name": doc.file_name, "source": doc.source,
        "chunk_index": c.index, "text": c.text, "page": c.page, "section": c.section,
    }


def _chunk(p: dict[str, Any]) -> Chunk:
    return Chunk(
        doc_id=p["document_id"], index=p["chunk_index"], text=p["text"], page=p.get("page"), section=p.get("section"),
        metadata={k: p.get(k) for k in ("file_name", "source", "owner_id", "visibility", "content_hash")},
    )
