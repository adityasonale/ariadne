"""Single typed config. Override any field with RAGPIPE_<FIELD> env vars (nested: RAGPIPE_INGESTION__DEVICE=cuda)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict


class IngestionConfig(BaseModel):
    data_dir: Path = Path("data/raw")              # source files (searched recursively)
    parsed_dir: Path = Path("data/parsed")         # parse cache, keyed by content hash
    db_path: Path = Path("data/rag.db")            # app database (schema: migrations/, applied manually)

    # Docling settings
    device: Literal["auto", "cuda", "mps", "cpu"] = "auto"
    num_threads: int = 4
    do_ocr: bool = False                           # born-digital PDFs don't need OCR; images always get it
    table_mode: Literal["accurate", "fast"] = "accurate"


class QdrantConfig(BaseModel):
    url: str = "http://localhost:6333"
    collection: str = "filings"


class LLMConfig(BaseModel):
    base_url: str = "http://localhost:8100/v1"   # llm-server (OpenAI-compatible)
    model: str = ""
    timeout_s: float = 60.0


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAGPIPE_", env_nested_delimiter="__")

    ingestion: IngestionConfig = IngestionConfig()
    qdrant: QdrantConfig = QdrantConfig()
    llm: LLMConfig = LLMConfig()


def get_settings() -> Settings:
    return Settings()
