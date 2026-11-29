from typing import Any, Protocol

from src.models import RetrievedChunk


class Retriever(Protocol):
    def retrieve(
        self, query: str, k: int, filters: dict[str, Any] | None = None
    ) -> list[RetrievedChunk]: ...
