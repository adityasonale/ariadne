from typing import Protocol

from src.models import RetrievedChunk


class Generator(Protocol):
    def generate(self, question: str, context: list[RetrievedChunk]) -> str: ...
