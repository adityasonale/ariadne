"""Public surface of the chunking package. Everything outside src/chunking talks to chunking through here.

`Chunker.chunk(document, native)` turns one parsed document into token-budgeted Chunks:
- with Docling's structured output (`native`): structure-aware chunks with heading path and page number;
- without it (plain text): paragraph/sentence packing to the same budget.
Token counts use the embedding model's tokenizer, so chunks fit its window.
"""

from __future__ import annotations

from typing import Any, Protocol

from src.chunking.text_splitter import split_text
from src.config import ChunkingConfig
from src.models import Chunk, Document

__all__ = ["Chunker", "Tokenizer", "create_chunker"]

VERSION = "chunk-v2"   # bump when chunking logic changes: it is part of the index fingerprint
# v2: epigraphs Docling labelled as headings are merged back into the text


class Tokenizer(Protocol):
    """Counts tokens. Production: Docling's HuggingFaceTokenizer, which HybridChunker also accepts."""

    def count_tokens(self, text: str) -> int: ...


class Chunker:
    def __init__(self, config: ChunkingConfig, tokenizer_name: str, tokenizer: Tokenizer):
        self.config = config
        self.tokenizer_name = tokenizer_name
        self._tokenizer = tokenizer
        self._structured: Any = None

    @property
    def fingerprint(self) -> str:
        return f"{VERSION}:{self.tokenizer_name}:max={self.config.max_tokens}"

    def chunk(self, document: Document, native: dict[str, Any] | None = None) -> list[Chunk]:
        if native:
            from src.chunking.docling_chunker import DoclingChunker

            if self._structured is None:
                self._structured = DoclingChunker(self._tokenizer)
            raw = [(c.text, c.page, c.section) for c in self._structured.chunk(native)]
        else:
            raw = [(t, None, None) for t in split_text(document.text, self.config.max_tokens,
                                                       self._tokenizer.count_tokens)]
        return [
            Chunk(chunk_id=f"{document.doc_id}:{i}", doc_id=document.doc_id, index=i,
                  text=text, page=page, section=section)
            for i, (text, page, section) in enumerate(raw)
        ]


def create_chunker(config: ChunkingConfig, embedding_model: str) -> Chunker:
    """The production chunker, counting tokens with `config.tokenizer` or else the embedding model's tokenizer."""
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer

    name = config.tokenizer or embedding_model
    return Chunker(config, name, HuggingFaceTokenizer.from_pretrained(name, max_tokens=config.max_tokens))
