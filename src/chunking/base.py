from typing import Protocol

from src.models import Chunk, Document


class Chunker(Protocol):
    def chunk(self, doc: Document) -> list[Chunk]: ...
