"""Cross-encoder reranking (sentence-transformers CrossEncoder), loaded lazily on first use.

Default model: BAAI/bge-reranker-v2-m3. Its raw output is a relevance logit; a sigmoid maps it to a 0-1 score.
On CUDA the model runs in fp16.
"""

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
        self.max_length = config.reranker_max_length
        self.batch_size = config.reranker_batch_size
        self._model: Any = None
        self._lock = threading.Lock()

    def _get(self) -> Any:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    self._model = self._load()
        return self._model

    def _load(self) -> Any:
        from sentence_transformers import CrossEncoder

        kwargs: dict[str, Any] = {}
        if self.device == "cuda":
            import torch

            kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
        log.info("Loading reranker %s on %s", self.model_name, self.device)
        return CrossEncoder(self.model_name, device=self.device, max_length=self.max_length, **kwargs)

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        import torch

        model = self._get()
        with self._lock:
            scores = model.predict([(query, p) for p in passages], batch_size=self.batch_size,
                                   activation_fn=torch.nn.Sigmoid(), show_progress_bar=False)
        return [float(s) for s in scores]
