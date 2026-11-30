"""Retrieval: hybrid search (dense + sparse, RRF fusion in Qdrant), dedup, cross-encoder reranking.

Public surface: src/retrieval/interface.py (re-exported here). Other packages import only `src.retrieval`.
"""

from src.retrieval.interface import *  # noqa: F403
from src.retrieval.interface import __all__  # noqa: F401
