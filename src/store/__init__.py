"""Vector store (Qdrant): one collection, dense + sparse vectors per chunk, viewer-filtered hybrid search.

Public surface: src/store/interface.py (re-exported here). Other packages import only `src.store`.
"""

from src.store.interface import *  # noqa: F403
from src.store.interface import __all__  # noqa: F401
