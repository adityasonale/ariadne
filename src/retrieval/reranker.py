"""Cross-encoder reranking (sentence-transformers CrossEncoder), loaded lazily on first use."""

from __future__ import annotations

import logging
import threading
from typing import Any

from src.config import RetrievalConfig, resolve_device

log = logging.getLogger(__name__)


class CrossEncoderReranker:
    def __init__(self, config: RetrievalConfig):
        assert config.reranker
        self.model_name = config.reranker
        self.device = resolve_device(config.reranker_device)
        self._model: Any = None
        self._lock = threading.Lock()

    def _get(self) -> Any:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import CrossEncoder

                    log.info("Loading reranker %s on %s", self.model_name, self.device)
                    self._model = CrossEncoder(self.model_name, device=self.device)
        return self._model

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        import torch

        model = self._get()
        with self._lock:
            scores = model.predict([(query, p) for p in passages], activation_fn=torch.nn.Sigmoid(),
                                   show_progress_bar=False)
        return [float(s) for s in scores]
