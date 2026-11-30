"""Retrieval metrics and the golden-set runner."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from src.eval import GoldenItem, Target, evaluate, load_golden
from src.eval import metrics as m
from src.models import Chunk, RetrievedChunk


def hit(file_name: str, text: str = "", page: int | None = None) -> RetrievedChunk:
    return RetrievedChunk(chunk=Chunk(chunk_id="c", doc_id="d", index=0, text=text, page=page,
                                      metadata={"file_name": file_name}), score=1.0)


class MetricsTest(unittest.TestCase):
    def test_values(self) -> None:
        ranked = [set(), {0}, set(), {0, 1}]   # target 0 at rank 2 (and again at 4), target 1 at rank 4
        self.assertEqual(m.recall_at_k(ranked, 2, 2), 0.5)
        self.assertEqual(m.recall_at_k(ranked, 2, 4), 1.0)
        self.assertEqual(m.hit_at_k(ranked, 1), 0.0)
        self.assertEqual(m.reciprocal_rank(ranked), 0.5)
        ideal = 1 + 1 / math.log2(3)
        self.assertAlmostEqual(m.ndcg_at_k(ranked, 2, 4), (1 / math.log2(3) + 1 / math.log2(5)) / ideal)

    def test_repeated_target_earns_gain_once(self) -> None:
        self.assertAlmostEqual(m.ndcg_at_k([{0}, {0}, {0}], 1, 3), 1.0)

    def test_nothing_found(self) -> None:
        self.assertEqual((m.recall_at_k([], 1, 5), m.reciprocal_rank([]), m.ndcg_at_k([set()], 1, 5)), (0, 0, 0))


class EvaluateTest(unittest.TestCase):
    def test_target_matching(self) -> None:
        t = Target(file_name="ACME.pdf", page=4, contains="net revenue")
        self.assertTrue(t.matches(hit("acme.pdf", "Net Revenue was up", 4).chunk))
        self.assertFalse(t.matches(hit("acme.pdf", "Net Revenue was up", 5).chunk))
        self.assertFalse(t.matches(hit("acme.pdf", "costs", 4).chunk))
        self.assertFalse(t.matches(hit("other.pdf", "net revenue", 4).chunk))

    def test_evaluate_uses_item_viewer_and_aggregates(self) -> None:
        calls = []

        def search(query, viewer, k=None):
            calls.append((query, viewer, k))
            return [hit("x.pdf"), hit("a.pdf")] if query == "q1" else [hit("b.pdf")]

        items = [GoldenItem(question="q1", relevant=[Target(file_name="a.pdf")]),
                 GoldenItem(question="q2", relevant=[Target(file_name="b.pdf")], viewer="mom")]
        report = evaluate(search, items, "aditya", 3)
        self.assertEqual(calls, [("q1", "aditya", 3), ("q2", "mom", 3)])
        self.assertEqual([r.ranks for r in report.results], [[2], [1]])
        self.assertAlmostEqual(report.aggregate["mrr"], 0.75)
        self.assertEqual(report.aggregate["recall@3"], 1.0)
        self.assertIn("questions=2", report.summary())

    def test_load_golden(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "g.jsonl"
            p.write_text('# comment\n{"question": "q", "relevant": [{"file_name": "a.pdf", "page": 2}]}\n\n')
            items = load_golden(p)
            self.assertEqual(items[0].relevant[0].page, 2)
            p.write_text('{"question": "q"}\n')
            with self.assertRaisesRegex(ValueError, "g.jsonl:1"):
                load_golden(p)
