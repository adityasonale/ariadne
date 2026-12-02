"""Public surface of the api package. Everything outside src/api talks to the HTTP layer through here.

Endpoints (all but /health need `X-API-Key`; add `X-Acting-As: <user>` to act for a delegating user):
  GET  /health            db + vector store reachability
  GET  /documents         documents the subject may see (own in any status, household when ok)
  POST /documents         multipart: file, visibility?, replace?, priority? -> 202 {"job_id", "document"}
  PATCH  /documents/{id}  {"visibility"} -> the document (owner, or a delegate acting as them)
  DELETE /documents/{id}  -> {"id", "status", "source_removed"}; removes the file if under data_dir/uploads_dir
  POST /retrieve          {"query", "k"?} -> top chunks the subject may see
  POST /ingest            {"path"?, "force"?, "visibility"?, "priority"?} -> 202 {"job_id"}; folder relative to data_dir
  GET  /ingest/{job_id}   job status with per-document items
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, Request, Response, status
from fastapi.responses import JSONResponse

from src.api.jobs import IngestFn, Worker
from src.api.routes import router
from src.config import IngestionConfig, Settings

__all__ = ["Services", "create_app", "create_services", "serve"]


@dataclass
class Services:
    """What the API needs. Tests inject fakes; production uses create_services()."""

    ingestion: IngestionConfig
    retriever: Any                 # has .retrieve(query, viewer, k)
    store: Any                     # has .healthy()
    ingest: IngestFn               # src.ingestion.ingest or a stand-in
    sync_index: Any = None         # callable run after each job (Indexer.sync); None = don't index
    worker: Worker | None = None   # set by create_app
    max_upload_bytes: int | None = None  # set by create_app from api.max_upload_mb


def create_services(settings: Settings) -> Services:
    """Production wiring: one embedder and one store shared by retrieval and indexing."""
    from src.embedding import create_embedder
    from src.indexing import create_indexer
    from src.ingestion import ingest
    from src.retrieval import create_retriever
    from src.store import create_store

    embedder = create_embedder(settings.embedding)
    store = create_store(settings.qdrant)
    indexer = create_indexer(settings, embedder=embedder, store=store)
    return Services(
        ingestion=settings.ingestion,
        retriever=create_retriever(settings, embedder=embedder, store=store),
        store=store, ingest=ingest, sync_index=indexer.sync,
    )


def create_app(settings: Settings, services: Services | None = None, run_worker: bool = True) -> FastAPI:
    services = services or create_services(settings)
    services.worker = Worker(services.ingestion, services.ingest, services.sync_index, settings.api.worker_poll_s)
    services.max_upload_bytes = settings.api.max_upload_mb * 2**20

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if run_worker:
            services.worker.start()
        try:
            yield
        finally:
            if run_worker:
                services.worker.stop()

    app = FastAPI(title="ariadne", version="0.1.0", lifespan=lifespan)
    app.include_router(router)

    @app.middleware("http")
    async def limit_upload_size(request: Request, call_next: Any) -> Response:
        """Refuse oversized uploads before the body is read (save_upload re-checks while copying)."""
        if request.method == "POST" and request.url.path == "/documents":
            length = request.headers.get("content-length")
            if length is None:
                return JSONResponse({"detail": "Content-Length required"}, status.HTTP_411_LENGTH_REQUIRED)
            if not length.isdigit() or int(length) > services.max_upload_bytes + 2**16:   # + multipart framing
                return JSONResponse({"detail": f"upload exceeds {settings.api.max_upload_mb} MB"},
                                    status.HTTP_413_REQUEST_ENTITY_TOO_LARGE)
        return await call_next(request)
    app.state.services = services
    return app


def serve(settings: Settings, host: str | None = None, port: int | None = None) -> None:
    import uvicorn

    uvicorn.run(create_app(settings), host=host or settings.api.host, port=port or settings.api.port)
