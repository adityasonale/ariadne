"""Structure-aware chunking of Docling output: respects headings, keeps tables whole where possible,
merges small neighbouring items, and splits oversized ones to the token budget (Docling's HybridChunker).

Before chunking, epigraphs that Docling mistook for headings (a chapter's opening quote, set apart like a
heading) are merged back into the text, so they neither replace the real heading nor split the chapter.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Any

_HEADER = "section_header"
_OPEN_QUOTE = "\"“‘'«"
_ATTRIBUTION_START = re.compile(r"^\s*[-—–]\s*[A-Z]")            # "-Batman (George Clooney) ..."
_INLINE_ATTRIBUTION = re.compile(r"[\"”’]\s*[-—–]\s*[A-Z]")       # '... him." -Hugo Strange in ...'
_QUOTE_ENDING = re.compile(r"[.!?…][\"”’]$")                      # 'Batman."'
_TITLE_THEN_QUOTE = re.compile(r"^(?P<title>.*?\S)\s+(?P<quote>[\"“].+)$")
_MIN_QUOTE_WORDS = 4                                              # shorter quoted parts are part of the title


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

        doc = DoclingDocument.model_validate(merge_epigraphs(native))
        out = []
        for c in self._chunker.chunk(dl_doc=doc):
            text = c.text.strip()
            if not text:
                continue
            headings = getattr(c.meta, "headings", None) or []
            out.append(RawChunk(text=text, page=_first_page(c.meta), section=" > ".join(headings) or None))
        return out


def merge_epigraphs(native: dict[str, Any]) -> dict[str, Any]:
    """A copy of a DoclingDocument dict with epigraph "headings" turned back into text:

    - a heading that is an epigraph (or a piece of one) becomes a text item, so it joins the chapter's body;
    - a real title with an epigraph stuck on ('Batman Forever (1995) "I'll bring the wine..."') keeps the
      title as its heading; the quote moves to the start of the next text item (its attribution, usually).
    """
    doc = copy.deepcopy(native)
    texts = doc.get("texts") or []
    order = _reading_order(doc)
    position = {i: n for n, i in enumerate(order)}

    def next_text(i: int) -> dict[str, Any] | None:
        for j in order[position[i] + 1:] if i in position else []:
            if texts[j].get("label") != _HEADER and texts[j].get("text", "").strip():
                return texts[j]
        return None

    for i in order:
        item = texts[i]
        if item.get("label") != _HEADER:
            continue
        text = item.get("text", "").strip()
        following = next_text(i)
        followed_by_attribution = following is not None and bool(_ATTRIBUTION_START.match(following["text"]))

        m = _TITLE_THEN_QUOTE.match(text)
        if m and following is not None and _looks_like_title(m.group("title")) \
                and len(m.group("quote").split()) >= _MIN_QUOTE_WORDS:
            title, quote = m.group("title"), m.group("quote")
            item["text"] = item["orig"] = title
            following["text"] = f"{quote} {following['text']}"
            following["orig"] = f"{quote} {following.get('orig', '')}".rstrip()
        elif _is_epigraph(text, followed_by_attribution):
            _demote(item)
    return doc


def _looks_like_title(text: str) -> bool:
    return bool(text) and text[0] not in _OPEN_QUOTE and not text[0].islower() and not _QUOTE_ENDING.search(text)


def _is_epigraph(text: str, followed_by_attribution: bool) -> bool:
    if not text:
        return False
    if text[0] in _OPEN_QUOTE:                         # '"This is why Superman works alone."'
        return True
    if _INLINE_ATTRIBUTION.search(text):               # epigraph and its attribution in one heading
        return True
    if text[0].islower():                              # continuation of a quote split across lines
        return True
    if _QUOTE_ENDING.search(text):                     # tail of a quote: 'Batman."'
        return True
    return followed_by_attribution and text[-1] in ".!?\"”’"


def _demote(item: dict[str, Any]) -> None:
    item["label"] = "text"
    item.pop("level", None)


def _reading_order(doc: dict[str, Any]) -> list[int]:
    """Indices into doc["texts"] in document order (depth-first through body and groups)."""
    order: list[int] = []
    groups = doc.get("groups") or []
    seen: set[str] = set()

    def walk(node: dict[str, Any]) -> None:
        for child in node.get("children") or []:
            ref = child.get("$ref", "")
            if ref in seen:
                continue
            seen.add(ref)
            kind, _, idx = ref.lstrip("#/").partition("/")
            if not idx.isdigit():
                continue
            if kind == "texts":
                order.append(int(idx))
                walk(doc["texts"][int(idx)])
            elif kind == "groups":
                walk(groups[int(idx)])

    walk(doc.get("body") or {})
    return order


def _first_page(meta: Any) -> int | None:
    for item in getattr(meta, "doc_items", None) or []:
        for prov in getattr(item, "prov", None) or []:
            if getattr(prov, "page_no", None) is not None:
                return int(prov.page_no)
    return None
