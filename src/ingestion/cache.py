"""On-disk cache of parsed content, keyed by content hash, so a file is never parsed twice.

Entries are blob-level: no owner, path or file name, because many owners can share one entry.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from src.models import Document


class ParseCache:
    def __init__(self, directory: Path):
        self.dir = directory
        self.dir.mkdir(parents=True, exist_ok=True)

    def _doc_path(self, content_hash: str) -> Path:
        return self.dir / f"{content_hash}.json"

    def native_path(self, content_hash: str) -> Path:
        return self.dir / f"{content_hash}.native.json"

    def has(self, content_hash: str) -> bool:
        return self._doc_path(content_hash).exists()

    def load(self, content_hash: str) -> Document:
        return Document.model_validate_json(self._doc_path(content_hash).read_text(encoding="utf-8"))

    def load_native(self, content_hash: str) -> dict[str, Any] | None:
        p = self.native_path(content_hash)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def save(self, doc: Document, native: dict[str, Any] | None = None) -> None:
        """`doc.doc_id` must be the content hash."""
        if native is not None:
            _atomic_write(self.native_path(doc.doc_id), json.dumps(native))
        else:
            self.native_path(doc.doc_id).unlink(missing_ok=True)
        _atomic_write(self._doc_path(doc.doc_id), doc.model_dump_json())


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
