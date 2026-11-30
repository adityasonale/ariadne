"""Retrieval metrics over ranked lists of relevance judgments.

`ranked[i]` is the set of golden-target indices the i-th retrieved chunk satisfies (empty = irrelevant).
A target counts once: only the first chunk that satisfies it earns gain, so nDCG stays within [0, 1].
"""

from __future__ import annotations

import math


def recall_at_k(ranked: list[set[int]], n_targets: int, k: int) -> float:
    if n_targets == 0:
        return 0.0
    found = set().union(*ranked[:k]) if ranked[:k] else set()
    return len(found) / n_targets


def hit_at_k(ranked: list[set[int]], k: int) -> float:
    return 1.0 if any(ranked[:k]) else 0.0


def reciprocal_rank(ranked: list[set[int]]) -> float:
    for i, targets in enumerate(ranked):
        if targets:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(ranked: list[set[int]], n_targets: int, k: int) -> float:
    if n_targets == 0:
        return 0.0
    seen: set[int] = set()
    dcg = 0.0
    for i, targets in enumerate(ranked[:k]):
        new = targets - seen
        if new:
            dcg += 1.0 / math.log2(i + 2)
            seen |= new
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(k, n_targets)))
    return dcg / ideal
