"""Structure-aware chunking of Docling output: respects headings, keeps tables whole where possible,
merges small neighbouring items, and splits oversized ones to the token budget (Docling's HybridChunker)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class RawChunk:
    text: str
    page: int | None
    section: str | None


class DoclingChunker:
    def __init__(self, tokenizer: Any):
        from docling_core.transforms.chunker.hybrid_chunker import HybridChunker

        self._chunker = HybridChunker(tokenizer=tokenizer, merge_peers=True)

    def chunk(self, native: dict[str, Any]) -> list[RawChunk]:
        from docling_core.types.doc import DoclingDocument

        doc = DoclingDocument.model_validate(native)
        out = []
        for c in self._chunker.chunk(dl_doc=doc):
            text = c.text.strip()
            if not text:
                continue
            headings = getattr(c.meta, "headings", None) or []
            out.append(RawChunk(text=text, page=_first_page(c.meta), section=" > ".join(headings) or None))
        return out


def _first_page(meta: Any) -> int | None:
    for item in getattr(meta, "doc_items", None) or []:
        for prov in getattr(item, "prov", None) or []:
            if getattr(prov, "page_no", None) is not None:
                return int(prov.page_no)
    return None
