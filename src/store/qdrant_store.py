"""Qdrant implementation of the vector store: one point per chunk, named dense + sparse vectors,
payload carrying the owning document's access fields so search can filter by viewer."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Iterator
from typing import Any

from qdrant_client import QdrantClient, models

from src.config import QdrantConfig

log = logging.getLogger(__name__)

DENSE, SPARSE = "dense", "sparse"
_POINT_NS = uuid.UUID("6b1f8a52-3c0e-4f7e-9a51-2f4d1c9e7b10")
_KEYWORD_FIELDS = ("document_id", "owner_id", "visibility", "content_hash")
_BATCH = 128


def point_id(document_id: str, index: int) -> str:
    return str(uuid.uuid5(_POINT_NS, f"{document_id}:{index}"))


def make_client(config: QdrantConfig) -> QdrantClient:
    if config.url == ":memory:":
        return QdrantClient(location=":memory:")
    if config.url.startswith(("http://", "https://")):
        return QdrantClient(url=config.url, timeout=int(config.timeout_s))
    return QdrantClient(path=config.url)   # embedded, on-disk


def _match(key: str, value: str) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def document_filter(document_id: str) -> models.Filter:
    return models.Filter(must=[_match("document_id", document_id)])


def viewer_filter(viewer_id: str) -> models.Filter:
    """Own documents, plus everyone's household documents."""
    return models.Filter(should=[_match("owner_id", viewer_id), _match("visibility", "household")])


class QdrantStore:
    def __init__(self, config: QdrantConfig, client: QdrantClient | None = None):
        self.collection = config.collection
        self.client = client or make_client(config)

    def ensure_collection(self, dim: int) -> bool:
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

    def upsert(self, points: list[models.PointStruct]) -> None:
        for i in range(0, len(points), _BATCH):
            self.client.upsert(self.collection, points=points[i:i + _BATCH], wait=True)

    def scroll_document(self, document_id: str, with_vectors: bool) -> Iterator[models.Record]:
        offset = None
        while True:
            records, offset = self.client.scroll(
                self.collection, scroll_filter=document_filter(document_id), limit=256,
                with_payload=True, with_vectors=with_vectors, offset=offset,
            )
            yield from records
            if offset is None:
                return

    def delete_document(self, document_id: str) -> None:
        self.client.delete(self.collection, points_selector=models.FilterSelector(filter=document_filter(document_id)),
                           wait=True)

    def set_payload(self, document_id: str, payload: dict[str, Any]) -> None:
        self.client.set_payload(self.collection, payload=payload, points=document_filter(document_id), wait=True)

    def hybrid_search(
        self, dense: list[float], sparse: models.SparseVector, viewer_id: str, limit: int, candidates: int
    ) -> list[models.ScoredPoint]:
        f = viewer_filter(viewer_id)
        prefetch = [models.Prefetch(query=dense, using=DENSE, limit=candidates, filter=f)]
        if sparse.indices:   # a query of only stopwords has no sparse terms
            prefetch.append(models.Prefetch(query=sparse, using=SPARSE, limit=candidates, filter=f))
        return self.client.query_points(
            self.collection, prefetch=prefetch, query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit, with_payload=True,
        ).points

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
