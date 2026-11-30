"""Vector store facade against Qdrant's in-memory mode."""

from __future__ import annotations

import unittest

from src.embedding import Embedder
from src.models import Chunk
from src.store import StoredDocument, VectorStore
from tests.helpers import FakeDense, embedding_config, store_config


def doc(doc_id: str, owner: str, visibility: str = "private", content: str = "h") -> StoredDocument:
    return StoredDocument(document_id=doc_id, content_hash=content, owner_id=owner, visibility=visibility,
                          file_name=f"{doc_id}.pdf", source=f"/data/{doc_id}.pdf")


class StoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.e = Embedder(embedding_config(), FakeDense())
        self.store = VectorStore(store_config())
        self.assertTrue(self.store.ensure_collection(self.e.dim))

    def put(self, d: StoredDocument, texts: list[str]) -> None:
        chunks = [Chunk(chunk_id=f"x:{i}", doc_id="x", index=i, text=t, page=i + 1) for i, t in enumerate(texts)]
        self.store.put_document(d, chunks, self.e.embed_documents(texts), self.e.sparse_documents(texts))

    def search(self, query: str, viewer: str, limit: int = 10):
        return self.store.search(self.e.embed_query(query), self.e.sparse_query(query), viewer, limit, 20)

    def test_ensure_collection_is_idempotent_and_checks_dim(self) -> None:
        self.assertFalse(self.store.ensure_collection(self.e.dim))
        with self.assertRaisesRegex(RuntimeError, "64-dim"):
            self.store.ensure_collection(32)

    def test_search_returns_chunks_with_document_fields(self) -> None:
        self.put(doc("d1", "u1"), ["revenue grew strongly", "litigation risk factors"])
        hits = self.search("revenue", "u1")
        top = hits[0].chunk
        self.assertEqual((top.doc_id, top.index, top.page, top.text), ("d1", 0, 1, "revenue grew strongly"))
        self.assertEqual(top.metadata["file_name"], "d1.pdf")
        self.assertEqual(top.metadata["owner_id"], "u1")

    def test_private_hidden_household_shared(self) -> None:
        self.put(doc("d1", "u1"), ["private revenue"])
        self.put(doc("d2", "u2", "household"), ["household revenue"])
        self.assertEqual({h.chunk.doc_id for h in self.search("revenue", "u1")}, {"d1", "d2"})
        self.assertEqual({h.chunk.doc_id for h in self.search("revenue", "u2")}, {"d2"})
        self.store.set_visibility("d1", "household")
        self.assertEqual({h.chunk.doc_id for h in self.search("revenue", "u2")}, {"d1", "d2"})

    def test_put_replaces_previous_chunks(self) -> None:
        self.put(doc("d1", "u1"), ["a", "b", "c"])
        self.put(doc("d1", "u1"), ["only one"])
        self.assertEqual(self.store.count(), 1)

    def test_copy_and_delete(self) -> None:
        self.put(doc("d1", "u1"), ["revenue one", "revenue two"])
        self.assertEqual(self.store.copy_document("d1", doc("d2", "u2")), 2)
        hits = self.search("revenue", "u2")
        self.assertEqual({(h.chunk.doc_id, h.chunk.metadata["owner_id"]) for h in hits}, {("d2", "u2")})
        self.store.delete_document("d1")
        self.assertEqual(self.search("revenue", "u1"), [])
        self.assertEqual(self.store.count(), 2)
        self.assertEqual(self.store.copy_document("missing", doc("d3", "u3")), 0)

    def test_length_mismatch_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.store.put_document(doc("d1", "u1"), [], [[0.0] * 64], [])

    def test_healthy(self) -> None:
        self.assertTrue(self.store.healthy())
