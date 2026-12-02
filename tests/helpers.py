"""Shared test fakes and fixtures: no models are loaded and no Qdrant server is needed."""

from __future__ import annotations

import hashlib
import math
import re
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from typing import Any

from src import users
from src.config import ChunkingConfig, EmbeddingConfig, IngestionConfig, QdrantConfig, RetrievalConfig
from src.db import connect, migrate
from src.ingestion import ParseResult, ingest
from src.models import Document

_WORD = re.compile(r"[a-z0-9]+")


class FakeParser:
    def __init__(self, fingerprint: str = "fake-1", fail_on: set[str] | None = None,
                 native: dict[str, Any] | None = None, with_native: bool = True):
        self._fingerprint = fingerprint
        self.fail_on = fail_on or set()
        self.native = native if native is not None else ({"pages": 1} if with_native else None)
        self.calls: list[str] = []

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    def supports(self, path: Path) -> bool:
        return path.suffix in {".txt", ".pdf"}

    def parse(self, path: Path, doc_id: str) -> ParseResult:
        self.calls.append(path.name)
        if path.name in self.fail_on:
            raise ValueError("corrupt file")
        doc = Document(doc_id=doc_id, source=str(path), text=path.read_text(),
                       metadata={"parser": self.fingerprint, "format": "txt", "pages": 1, "file_name": path.name})
        return ParseResult(doc, native=self.native)


class FakeDense:
    """Bag-of-words hashed into `dim` buckets, normalized: texts sharing words are similar."""

    def __init__(self, dim: int = 64, name: str = "fake-dense"):
        self._dim, self._name = dim, name
        self.inputs: list[str] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, texts: list[str]) -> list[list[float]]:
        self.inputs.extend(texts)
        out = []
        for t in texts:
            v = [0.0] * self._dim
            v[0] = 1e-3   # never all-zero
            for w in _WORD.findall(t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self._dim] += 1.0
            n = math.sqrt(sum(x * x for x in v))
            out.append([x / n for x in v])
        return out


class WordTokenizer:
    def count_tokens(self, text: str) -> int:
        return len(text.split())


class PipelineCase(unittest.TestCase):
    """Temp database with users aditya (admin), mom, guest, karen (machine, delegated by mom), and a data dir."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.data = self.root / "raw"
        self.data.mkdir()
        self.cfg = IngestionConfig(data_dir=self.data, parsed_dir=self.root / "parsed", db_path=self.root / "rag.db",
                                   uploads_dir=self.root / "uploads")
        migrate(self.cfg.db_path)
        with closing(connect(self.cfg.db_path)) as conn:
            self.aditya = users.create_user(conn, "aditya", "human", "admin")
            self.mom = users.create_user(conn, "mom", "human")
            self.guest = users.create_user(conn, "guest", "human", "guest")
            self.karen = users.create_user(conn, "karen", "machine")
            users.add_delegation(conn, self.karen, self.mom)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write(self, name: str, text: str) -> Path:
        p = self.data / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        return p

    def ingest(self, owner: str = "aditya", subdir: str = "", **kw):
        cfg = self.cfg.model_copy(update={"data_dir": self.data / subdir}) if subdir else self.cfg
        return ingest(cfg, owner, parser=kw.pop("parser", None) or FakeParser(with_native=False), **kw)

    def conn(self):
        return closing(connect(self.cfg.db_path))


def store_config() -> QdrantConfig:
    return QdrantConfig(url=":memory:", collection="test")


def embedding_config() -> EmbeddingConfig:
    return EmbeddingConfig(model="fake-dense", query_instruction="query: ")


def chunking_config(max_tokens: int = 40) -> ChunkingConfig:
    return ChunkingConfig(max_tokens=max_tokens)


def retrieval_config(**kw: Any) -> RetrievalConfig:
    return RetrievalConfig(**{"reranker": None, "k": 5, "candidates": 20, **kw})


def make_stack(case: PipelineCase, max_tokens: int = 40, dense: FakeDense | None = None):
    """Embedder, store, chunker, indexer and retriever wired together over fakes and in-memory Qdrant."""
    from src.chunking import Chunker
    from src.embedding import Embedder
    from src.indexing import Indexer
    from src.retrieval import Retriever
    from src.store import VectorStore

    embedder = Embedder(embedding_config(), dense or FakeDense())
    store = VectorStore(store_config())
    chunker = Chunker(chunking_config(max_tokens), "words", WordTokenizer())
    indexer = Indexer(case.cfg, chunker, embedder, store)
    retriever = Retriever(retrieval_config(), case.cfg.db_path, embedder, store)
    return embedder, store, chunker, indexer, retriever
