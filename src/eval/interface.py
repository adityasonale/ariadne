"""Public surface of the eval package. Everything outside src/eval talks to evaluation through here.

Golden set: JSONL, one question per line; a chunk is relevant if it matches any target:
  {"question": "What was 2023 net revenue?",
   "relevant": [{"file_name": "acme-10k-2023.pdf", "page": 41, "contains": "net revenue"}],
   "viewer": "aditya"}                 # optional; defaults to the viewer passed to evaluate()
Target fields: file_name (required, case-insensitive), page (optional), contains (optional, case-insensitive).
Metrics: recall@k, hit@k, MRR, nDCG@k.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Protocol

from pydantic import BaseModel

from src.eval import metrics
from src.models import Chunk, RetrievedChunk

__all__ = ["EvalReport", "GoldenItem", "QuestionResult", "SearchFn", "Target", "evaluate", "load_golden"]


class Target(BaseModel):
    file_name: str
    page: int | None = None
    contains: str | None = None

    def matches(self, chunk: Chunk) -> bool:
        if (chunk.metadata.get("file_name") or "").lower() != self.file_name.lower():
            return False
        if self.page is not None and chunk.page != self.page:
            return False
        return self.contains is None or self.contains.lower() in chunk.text.lower()


class GoldenItem(BaseModel):
    question: str
    relevant: list[Target]
    viewer: str | None = None


class SearchFn(Protocol):
    """Anything that retrieves like Retriever.retrieve."""

    def __call__(self, query: str, viewer: str, k: int | None = None) -> list[RetrievedChunk]: ...


@dataclass
class QuestionResult:
    question: str
    recall: float
    hit: float
    rr: float
    ndcg: float
    ranks: list[int]          # 1-based ranks of relevant chunks in the top k


@dataclass
class EvalReport:
    k: int
    results: list[QuestionResult] = field(default_factory=list)

    def _mean(self, attr: str) -> float:
        return mean(getattr(r, attr) for r in self.results) if self.results else 0.0

    @property
    def aggregate(self) -> dict[str, float]:
        return {f"recall@{self.k}": self._mean("recall"), f"hit@{self.k}": self._mean("hit"),
                "mrr": self._mean("rr"), f"ndcg@{self.k}": self._mean("ndcg")}

    def summary(self) -> str:
        agg = " ".join(f"{name}={value:.3f}" for name, value in self.aggregate.items())
        return f"questions={len(self.results)} {agg}"


def load_golden(path: Path) -> list[GoldenItem]:
    items = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip() and not line.lstrip().startswith("#"):
            try:
                items.append(GoldenItem.model_validate(json.loads(line)))
            except ValueError as e:
                raise ValueError(f"{path}:{n}: {e}") from e
    return items


def evaluate(search: SearchFn, items: list[GoldenItem], viewer: str, k: int) -> EvalReport:
    report = EvalReport(k=k)
    for item in items:
        hits = search(item.question, item.viewer or viewer, k)
        ranked = [{i for i, t in enumerate(item.relevant) if t.matches(h.chunk)} for h in hits]
        n = len(item.relevant)
        report.results.append(QuestionResult(
            question=item.question,
            recall=metrics.recall_at_k(ranked, n, k), hit=metrics.hit_at_k(ranked, k),
            rr=metrics.reciprocal_rank(ranked[:k]), ndcg=metrics.ndcg_at_k(ranked, n, k),
            ranks=[i + 1 for i, r in enumerate(ranked[:k]) if r],
        ))
    return report
