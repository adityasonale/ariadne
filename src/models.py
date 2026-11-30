"""Shared data types passed between pipeline stages."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Document(BaseModel):
    """A parsed source file (e.g. one 10-K filing)."""

    doc_id: str                      # stable id, e.g. content hash
    source: str                      # file path or URL
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    """A retrievable unit of a Document."""

    chunk_id: str                    # f"{doc_id}:{index}"
    doc_id: str
    index: int                       # position within the document, from 0
    text: str
    page: int | None = None
    section: str | None = None       # heading path, e.g. "Item 7 > Liquidity"
    parent_id: str | None = None     # for parent-child chunking
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def embed_text(self) -> str:
        """What gets embedded: the heading path gives the chunk its context."""
        return f"{self.section}\n{self.text}" if self.section else self.text


class RetrievedChunk(BaseModel):
    """A Chunk returned by retrieval, with its score."""

    chunk: Chunk
    score: float
