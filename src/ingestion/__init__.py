"""Parse source files into Documents (via Docling); track content hashes for incremental ingestion."""

from src.ingestion.base import ParseResult, Parser
from src.ingestion.pipeline import IngestReport, ingest, load_documents

__all__ = ["IngestReport", "ParseResult", "Parser", "ingest", "load_documents"]
