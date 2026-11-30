"""Dense embeddings with sentence-transformers. The model is loaded lazily, on first use."""

from __future__ import annotations

import logging
import threading
from typing import Any

from src.config import EmbeddingConfig, resolve_device

log = logging.getLogger(__name__)


class SentenceTransformerModel:
    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self._model: Any = None
        self._lock = threading.Lock()   # one model, shared by API request threads and the ingestion worker

    @property
    def name(self) -> str:
        return self.config.model

    def _get(self) -> Any:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    self._model = self._load()
        return self._model

    def _load(self) -> Any:
        from sentence_transformers import SentenceTransformer

        device = resolve_device(self.config.device)
        kwargs: dict[str, Any] = {}
        if device == "cuda":
            import torch

            kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
        log.info("Loading embedding model %s on %s", self.config.model, device)
        model = SentenceTransformer(self.config.model, device=device, **kwargs)
        model.max_seq_length = self.config.max_seq_length
        return model

    @property
    def dim(self) -> int:
        return int(self._get().get_embedding_dimension())

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get()
        with self._lock:
            vectors = model.encode(
                texts, batch_size=self.config.batch_size, normalize_embeddings=True,
                convert_to_numpy=True, show_progress_bar=False,
            )
        return vectors.astype("float32").tolist()
