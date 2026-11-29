from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from src.models import Document


@dataclass
class ParseResult:
    document: Document
    native: dict[str, Any] | None = None   # parser's own structured output (e.g. DoclingDocument dict), cached for chunking


class Parser(Protocol):
    @property
    def fingerprint(self) -> str:
        """Identifies parser + settings. A change forces re-parsing of cached files."""
        ...

    def supports(self, path: Path) -> bool: ...

    def parse(self, path: Path, doc_id: str) -> ParseResult: ...
