"""Token-budgeted splitter for plain text (no parser structure available): paragraphs, then sentences, then words."""

from __future__ import annotations

import re
from collections.abc import Callable

_PARAGRAPH = re.compile(r"\n\s*\n")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def split_text(text: str, max_tokens: int, count: Callable[[str], int]) -> list[str]:
    pieces: list[str] = []
    for para in _PARAGRAPH.split(text):
        para = para.strip()
        if para:
            pieces.extend(_fit(para, max_tokens, count))
    return _pack(pieces, max_tokens, count, sep="\n\n")


def _fit(text: str, max_tokens: int, count: Callable[[str], int]) -> list[str]:
    """Break one paragraph into pieces that each fit."""
    if count(text) <= max_tokens:
        return [text]
    sentences = [s for s in _SENTENCE.split(text) if s.strip()]
    if len(sentences) > 1:
        out: list[str] = []
        for s in sentences:
            out.extend(_fit(s, max_tokens, count))
        return _pack(out, max_tokens, count, sep=" ")
    return _split_words(text, max_tokens, count)


def _split_words(text: str, max_tokens: int, count: Callable[[str], int]) -> list[str]:
    out, current = [], []
    for word in text.split():
        if current and count(" ".join([*current, word])) > max_tokens:
            out.append(" ".join(current))
            current = []
        current.append(word)
    if current:
        out.append(" ".join(current))
    return out


def _pack(pieces: list[str], max_tokens: int, count: Callable[[str], int], sep: str) -> list[str]:
    """Greedily join consecutive pieces while they fit."""
    out: list[str] = []
    current, current_tokens = "", 0
    for piece in pieces:
        n = count(piece)
        if current and current_tokens + n <= max_tokens:
            current, current_tokens = current + sep + piece, current_tokens + n
        else:
            if current:
                out.append(current)
            current, current_tokens = piece, n
    if current:
        out.append(current)
    return out
