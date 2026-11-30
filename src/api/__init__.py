"""FastAPI layer: /health, /documents, /retrieve, /ingest, /ingest/{job_id}; API-key auth with delegation.

Public surface: src/api/interface.py (re-exported here). Other packages import only `src.api`.
"""

from src.api.interface import *  # noqa: F403
from src.api.interface import __all__  # noqa: F401
