"""BM25-style sparse vectors for keyword matching (tickers, item numbers, exact financial terms).

Terms are hashed into a 32-bit index space, so there is no vocabulary to build or store.
Documents get BM25 term-frequency saturation; queries get weight 1 per term.
The IDF half of BM25 is applied by Qdrant (sparse vector modifier IDF), over the whole collection.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass

from src.config import EmbeddingConfig

VERSION = "bm25-hash-v1"   # bump when tokenization or weighting changes: it is part of the index fingerprint

_TOKEN = re.compile(r"[a-z0-9]+(?:[.'&][a-z0-9]+)*")
_STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been before being below between both
but by can could did do does doing down during each few for from further had has have having he her here hers
him his how i if in into is it its itself just me more most my no nor not of off on once only or other our ours
out over own same she should so some such than that the their theirs them then there these they this those
through to too under until up very was we were what when where which while who whom why will with would you your
""".split())


@dataclass(frozen=True)
class SparseVector:
    indices: list[int]
    values: list[float]


def tokenize(text: str) -> list[str]:
    tokens = []
    for t in _TOKEN.findall(text.lower()):
        if t.endswith("'s"):
            t = t[:-2]
        if t and t not in _STOPWORDS:
            tokens.append(t)
    return tokens


def term_index(term: str) -> int:
    return int.from_bytes(hashlib.blake2b(term.encode(), digest_size=4).digest(), "little")


class BM25Encoder:
    def __init__(self, config: EmbeddingConfig):
        self.k1, self.b, self.avg_len = config.bm25_k1, config.bm25_b, config.bm25_avg_len

    @property
    def fingerprint(self) -> str:
        return f"{VERSION}:k1={self.k1}:b={self.b}:avg={self.avg_len}"

    def encode_document(self, text: str) -> SparseVector:
        tokens = tokenize(text)
        norm = self.k1 * (1 - self.b + self.b * len(tokens) / self.avg_len)
        return _merge({t: tf * (self.k1 + 1) / (tf + norm) for t, tf in Counter(tokens).items()})

    def encode_query(self, text: str) -> SparseVector:
        return _merge({t: 1.0 for t in tokenize(text)})


def _merge(weights: dict[str, float]) -> SparseVector:
    by_index: dict[int, float] = {}
    for term, w in weights.items():  # two terms hashing to one index (rare) share it
        i = term_index(term)
        by_index[i] = by_index.get(i, 0.0) + w
    indices = sorted(by_index)
    return SparseVector(indices, [by_index[i] for i in indices])
