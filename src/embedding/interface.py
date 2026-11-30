"""Public surface of the embedding package. Everything outside src/embedding talks to embedding through here.

One `Embedder` produces both representations a chunk or query needs:
dense vectors (sentence-transformers, normalized, cosine) and sparse BM25-style vectors (keyword match).
"""

from __future__ import annotations

from typing import Protocol

from src.config import EmbeddingConfig
from src.embedding.sparse import BM25Encoder, SparseVector

__all__ = ["DenseModel", "Embedder", "SparseVector", "create_embedder"]


class DenseModel(Protocol):
    """A dense text encoder. Inject a fake one in tests to avoid loading a model."""

    @property
    def name(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def encode(self, texts: list[str]) -> list[list[float]]: ...


class Embedder:
    def __init__(self, config: EmbeddingConfig, dense: DenseModel):
        self.config = config
        self._dense = dense
        self._sparse = BM25Encoder(config)

    @property
    def fingerprint(self) -> str:
        """Identifies everything that shapes the vectors. A change means the index must be rebuilt."""
        return f"{self._dense.name}|{self._sparse.fingerprint}"

    @property
    def dim(self) -> int:
        """Dense vector size (loads the model)."""
        return self._dense.dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._dense.encode(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._dense.encode([self.config.query_instruction + text])[0]

    def sparse_documents(self, texts: list[str]) -> list[SparseVector]:
        return [self._sparse.encode_document(t) for t in texts]

    def sparse_query(self, text: str) -> SparseVector:
        return self._sparse.encode_query(text)


def create_embedder(config: EmbeddingConfig) -> Embedder:
    """The production embedder: sentence-transformers model from config (loaded on first use)."""
    from src.embedding.dense import SentenceTransformerModel

    return Embedder(config, SentenceTransformerModel(config))
