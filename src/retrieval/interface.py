"""Public surface of the retrieval package. Everything outside src/retrieval talks to retrieval through here.

`Retriever.retrieve(query, viewer)`:
  1. embed the query (dense + sparse);
  2. hybrid search over what the viewer may see (own + household), fused with RRF in the store, fetching a
     candidate pool that grows with k (see pool_size) so the reranker selects from more than k;
  3. drop hits the documents table no longer allows (deleted, or made private since the index last synced),
     then duplicate content (same file shared by two owners), keeping the viewer's own copy;
  4. rerank the candidates with a cross-encoder (if configured) and return the top k.
Scores are reranker probabilities (0-1) when reranking, RRF fusion scores otherwise.
Authorization of *who may retrieve as the viewer* is the caller's job (see src.users.require_can_read_as).
"""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from typing import Protocol

from src.config import RetrievalConfig, Settings
from src.db import connect
from src.embedding import Embedder
from src.ingestion import readable_document_ids
from src.models import RetrievedChunk
from src.store import VectorStore
from src.users import get_user

__all__ = ["Reranker", "Retriever", "create_retriever"]


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


class Retriever:
    def __init__(self, config: RetrievalConfig, db_path: Path, embedder: Embedder, store: VectorStore,
                 reranker: Reranker | None = None):
        self.config, self.db_path = config, db_path
        self.embedder, self.store, self.reranker = embedder, store, reranker

    def pool_size(self, k: int) -> int:
        """How many candidates to fetch and rerank for a top-k request: grows with k, within floor and ceiling."""
        c = self.config
        return max(k, min(max(c.candidates, c.candidates_per_k * k), c.max_candidates))

    def retrieve(self, query: str, viewer: str, k: int | None = None) -> list[RetrievedChunk]:
        """Top-k chunks for `query` among documents `viewer` (user name or id) may read."""
        k = k or self.config.k
        query = query.strip()
        if not query:
            return []
        with closing(connect(self.db_path)) as conn:
            viewer_u = get_user(conn, viewer)
        if not viewer_u.active:
            raise PermissionError("User is disabled")

        pool = self.pool_size(k)
        hits = self.store.search(self.embedder.embed_query(query), self.embedder.sparse_query(query),
                                 viewer_u.id, limit=pool, candidates=pool)
        with closing(connect(self.db_path)) as conn:   # the index can lag a deletion or visibility change
            allowed = readable_document_ids(conn, viewer_u.id, sorted({h.chunk.doc_id for h in hits}))
        hits = _dedupe([h for h in hits if h.chunk.doc_id in allowed], viewer_u.id)
        if self.reranker is not None and hits:
            scores = self.reranker.score(query, [h.chunk.embed_text for h in hits])
            hits = [h.model_copy(update={"score": s}) for h, s in zip(hits, scores)]
            hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]


def _dedupe(hits: list[RetrievedChunk], viewer_id: str) -> list[RetrievedChunk]:
    """One hit per (content, chunk position); the viewer's own copy replaces another owner's, in place."""
    out: list[RetrievedChunk] = []
    where: dict[tuple, int] = {}
    for h in hits:
        key = (h.chunk.metadata.get("content_hash"), h.chunk.index)
        if key not in where:
            where[key] = len(out)
            out.append(h)
        elif h.chunk.metadata.get("owner_id") == viewer_id:
            i = where[key]
            out[i] = h.model_copy(update={"score": out[i].score})
    return out


def create_retriever(settings: Settings, embedder: Embedder | None = None,
                     store: VectorStore | None = None) -> Retriever:
    """Production wiring. Pass `embedder`/`store` to share them with indexing (one model in memory)."""
    from src.embedding import create_embedder
    from src.retrieval.reranker import CrossEncoderReranker
    from src.store import create_store

    cfg = settings.retrieval
    return Retriever(
        cfg, settings.ingestion.db_path,
        embedder or create_embedder(settings.embedding),
        store or create_store(settings.qdrant),
        CrossEncoderReranker(cfg) if cfg.reranker else None,
    )
