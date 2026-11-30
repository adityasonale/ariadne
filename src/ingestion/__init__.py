"""Parse source files into Documents (via Docling); track content hashes for incremental ingestion.

Public surface: src/ingestion/interface.py (re-exported here). Other packages import only `src.ingestion`.
"""

from src.ingestion.interface import *  # noqa: F403
from src.ingestion.interface import __all__  # noqa: F401
