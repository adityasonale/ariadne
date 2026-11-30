"""Keep the vector store in sync with ingested documents: chunk -> embed -> store, incrementally.

Public surface: src/indexing/interface.py (re-exported here). Other packages import only `src.indexing`.
"""

from src.indexing.interface import *  # noqa: F403
from src.indexing.interface import __all__  # noqa: F401
