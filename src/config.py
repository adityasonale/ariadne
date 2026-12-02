"""Single typed config. Override any field with ARIADNE_<FIELD> env vars (nested: ARIADNE_INGESTION__DEVICE=cuda),
or put the same variables in a `.env` file at the project root (real environment variables win).
Machine-specific values such as local model paths belong in `.env`; see `.env.example`."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

Device = Literal["auto", "cuda", "mps", "cpu"]
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"   # project root, whatever the working directory


class IngestionConfig(BaseModel):
    data_dir: Path = Path("data/raw")              # source files (searched recursively)
    parsed_dir: Path = Path("data/parsed")         # parse cache, keyed by content hash
    uploads_dir: Path = Path("data/uploads")       # files sent to POST /documents, as <owner id>/<file name>
    db_path: Path = Path("data/rag.db")            # app database (`ariadne db migrate` creates/updates it)

    # Docling settings
    device: Device = "auto"
    num_threads: int = 4
    do_ocr: bool = False                           # born-digital PDFs don't need OCR; images always get it
    table_mode: Literal["accurate", "fast"] = "accurate"
    # folder with pre-downloaded Docling models, laid out as <org>--<repo> (e.g. docling-project--docling-models);
    # None = Docling downloads them into the Hugging Face cache on first use
    artifacts_path: Path | None = None


class EmbeddingConfig(BaseModel):
    model: str = "BAAI/bge-base-en-v1.5"           # HF id or local path (sentence-transformers)
    query_instruction: str = "Represent this sentence for searching relevant passages: "  # bge: queries only
    device: Device = "auto"
    batch_size: int = 32
    max_seq_length: int = 512
    # sparse (BM25-style) vectors; IDF is applied by Qdrant, so only term-frequency saturation happens here
    bm25_k1: float = 1.2
    bm25_b: float = 0.75
    bm25_avg_len: float = 256.0                    # expected chunk length in terms


class ChunkingConfig(BaseModel):
    tokenizer: str | None = None                   # None = use embedding.model's tokenizer (keep them in sync)
    max_tokens: int = 480                          # under the embedder's 512 window, leaving room for headings


class QdrantConfig(BaseModel):
    url: str = "http://localhost:6333"             # or ":memory:" / a local directory path (embedded mode)
    collection: str = "ariadne_chunks"             # one collection for all owners; access is filtered per viewer
    timeout_s: float = 30.0


class RetrievalConfig(BaseModel):
    k: int = 5
    # candidate pool (per-branch prefetch for hybrid search, and what the reranker chooses from):
    # min(max(candidates, candidates_per_k * k), max_candidates), and never below k
    candidates: int = 40                           # floor, for small k
    candidates_per_k: int = 3                      # pool grows with k so reranking can still select, not just reorder
    max_candidates: int = 300                      # ceiling, bounds reranking time
    reranker: str | None = "BAAI/bge-reranker-v2-m3"  # HF id or local path; None disables reranking
    reranker_device: Device = "auto"
    reranker_max_length: int = 512                 # query + chunk tokens; chunks are <=480, longer input costs time
    reranker_batch_size: int = 16


class ApiConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000
    worker_poll_s: float = 2.0                     # ingestion worker: how often to look for queued jobs
    max_upload_mb: int = 200                       # POST /documents body limit


class EvalConfig(BaseModel):
    golden_path: Path = Path("data/eval/golden.jsonl")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ARIADNE_", env_nested_delimiter="__",
                                      env_file=ENV_FILE, env_file_encoding="utf-8", extra="ignore")

    ingestion: IngestionConfig = IngestionConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    chunking: ChunkingConfig = ChunkingConfig()
    qdrant: QdrantConfig = QdrantConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    api: ApiConfig = ApiConfig()
    eval: EvalConfig = EvalConfig()


def get_settings() -> Settings:
    return Settings()


def resolve_device(device: Device) -> str:
    """'auto' -> cuda, mps or cpu, whichever is available."""
    if device != "auto":
        return device
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
