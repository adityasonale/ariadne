"""Indexing sync and retrieval end to end: ingest (fake parser) -> chunk -> embed (fake) -> in-memory Qdrant."""

from __future__ import annotations

import unittest

from src.config import ChunkingConfig
from src.indexing import Indexer
from src.retrieval import Retriever
from tests.helpers import FakeDense, PipelineCase, make_stack, retrieval_config

FILING = ("Item 7 liquidity: cash and equivalents were 4.2 billion.\n\n"
          "Item 1A risk factors: supply chain disruption and litigation.")


class IndexingTest(PipelineCase):
    def setUp(self) -> None:
        super().setUp()
        self.embedder, self.store, self.chunker, self.indexer, self.retriever = make_stack(self, max_tokens=12)
        self.write("aditya/acme.txt", FILING)
        self.ingest("aditya", subdir="aditya")

    def test_first_sync_embeds_then_nothing_to_do(self) -> None:
        r = self.indexer.sync()
        self.assertEqual((len(r.embedded), r.chunks), (1, 2))
        self.assertEqual(self.store.count(), 2)
        r = self.indexer.sync()
        self.assertEqual((len(r.embedded), len(r.unchanged)), (0, 1))

    def test_visibility_change_updates_payload_only(self) -> None:
        self.indexer.sync()
        self.ingest("aditya", subdir="aditya", visibility="household")
        r = self.indexer.sync()
        self.assertEqual((len(r.updated), len(r.embedded)), (1, 0))
        self.assertTrue(self.retriever.retrieve("liquidity cash", "mom"))

    def test_same_content_for_another_owner_is_copied(self) -> None:
        self.indexer.sync()
        self.write("mom/acme-copy.txt", FILING)
        self.ingest("mom", subdir="mom")
        dense = self.embedder._dense
        before = len(dense.inputs)
        r = self.indexer.sync()
        self.assertEqual((len(r.copied), len(r.embedded)), (1, 0))
        self.assertEqual(len(dense.inputs), before)          # nothing re-embedded
        self.assertEqual(self.store.count(), 4)

    def test_changed_content_reembedded_and_deleted_removed(self) -> None:
        self.indexer.sync()
        self.write("aditya/acme.txt", "Completely new text about dividends.")
        self.ingest("aditya", subdir="aditya")
        r = self.indexer.sync()
        self.assertEqual(len(r.embedded), 1)
        self.assertEqual(self.store.count(), 1)
        (self.data / "aditya" / "acme.txt").unlink()
        self.ingest("aditya", subdir="aditya")
        r = self.indexer.sync()
        self.assertEqual(len(r.removed), 1)
        self.assertEqual(self.store.count(), 0)

    def test_settings_change_reindexes(self) -> None:
        self.indexer.sync()
        from src.chunking import Chunker
        from tests.helpers import WordTokenizer

        other = Indexer(self.cfg, Chunker(ChunkingConfig(max_tokens=100), "words", WordTokenizer()),
                        self.embedder, self.store)
        r = other.sync()
        self.assertEqual((len(r.embedded), r.chunks), (1, 1))
        self.assertEqual(self.store.count(), 1)

    def test_fresh_collection_forgets_old_state(self) -> None:
        self.indexer.sync()
        _, store2, chunker, _, _ = make_stack(self, max_tokens=12)     # new in-memory store = empty collection
        r = Indexer(self.cfg, self.chunker, self.embedder, store2).sync()
        self.assertEqual(len(r.embedded), 1)
        self.assertEqual(store2.count(), 2)

    def test_failed_document_does_not_stop_sync(self) -> None:
        self.write("aditya/b.txt", "second filing about revenue")
        self.ingest("aditya", subdir="aditya")
        for p in self.cfg.parsed_dir.glob("*.json"):
            if "revenue" in p.read_text():
                p.unlink()                                   # parse cache lost for one document
        r = self.indexer.sync()
        self.assertEqual((len(r.embedded), len(r.failed)), (1, 1))


class RetrievalTest(PipelineCase):
    def setUp(self) -> None:
        super().setUp()
        self.embedder, self.store, _, self.indexer, self.retriever = make_stack(self, max_tokens=12)
        self.write("aditya/acme.txt", FILING)
        self.write("aditya/notes.txt", "Grocery list: apples, bread, coffee.")
        self.ingest("aditya", subdir="aditya")
        self.write("mom/warranty.txt", "Washing machine warranty expires in March.")
        self.ingest("mom", subdir="mom", visibility="household")
        self.indexer.sync()

    def files(self, hits) -> list[str]:
        return [h.chunk.metadata["file_name"] for h in hits]

    def test_finds_relevant_chunk_first(self) -> None:
        hits = self.retriever.retrieve("litigation risk factors", "aditya", k=3)
        self.assertEqual(self.files(hits)[0], "acme.txt")
        self.assertIn("litigation", hits[0].chunk.text)

    def test_viewer_sees_own_and_household_only(self) -> None:
        self.assertIn("warranty.txt", self.files(self.retriever.retrieve("warranty", "aditya", k=10)))
        mom = self.files(self.retriever.retrieve("liquidity cash grocery warranty", "mom", k=10))
        self.assertEqual(set(mom), {"warranty.txt"})

    def test_shared_content_appears_once_as_viewers_own(self) -> None:
        self.write("aditya/warranty-copy.txt", "Washing machine warranty expires in March.")
        self.ingest("aditya", subdir="aditya")
        self.indexer.sync()
        hits = self.retriever.retrieve("washing machine warranty", "aditya", k=10)
        warranty = [h for h in hits if "Washing" in h.chunk.text]
        self.assertEqual(len(warranty), 1)
        self.assertEqual(warranty[0].chunk.metadata["owner_id"], self.aditya.id)

    def test_reranker_reorders(self) -> None:
        class PreferGroceries:
            def score(self, query, passages):
                return [1.0 if "Grocery" in p else 0.1 for p in passages]

        r = Retriever(retrieval_config(), self.cfg.db_path, self.embedder, self.store, PreferGroceries())
        hits = r.retrieve("liquidity", "aditya", k=2)
        self.assertEqual(self.files(hits)[0], "notes.txt")
        self.assertEqual(hits[0].score, 1.0)

    def test_pool_grows_with_k_within_bounds(self) -> None:
        r = Retriever(retrieval_config(candidates=40, candidates_per_k=3, max_candidates=300),
                      self.cfg.db_path, self.embedder, self.store)
        self.assertEqual([r.pool_size(k) for k in (1, 5, 13, 14, 50, 100, 400)], [40, 40, 40, 42, 150, 300, 400])

    def test_empty_query_unknown_and_disabled_viewer(self) -> None:
        self.assertEqual(self.retriever.retrieve("   ", "aditya"), [])
        with self.assertRaises(LookupError):
            self.retriever.retrieve("x", "nobody")
        with self.conn() as conn, conn:
            conn.execute("UPDATE users SET disabled_at = 'now' WHERE name = 'mom'")
        with self.assertRaises(PermissionError):
            self.retriever.retrieve("warranty", "mom")


if __name__ == "__main__":
    unittest.main()
