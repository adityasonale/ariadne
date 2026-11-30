"""Embedding models (batched, on-device): dense vectors plus BM25-style sparse vectors.

Public surface: src/embedding/interface.py (re-exported here). Other packages import only `src.embedding`.
"""

from src.embedding.interface import *  # noqa: F403
from src.embedding.interface import __all__  # noqa: F401
