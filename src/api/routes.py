"""HTTP endpoints. All but /health need `X-API-Key`; `X-Acting-As: <user>` acts for a delegating user.
Services come from `request.app.state.services` (set by create_app)."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from pydantic import BaseModel, Field

from src.api import jobs
from src.api.auth import Principal, resolve
from src.db import connect
from src.ingestion import list_visible_documents


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int | None = Field(default=None, ge=1, le=100)


class ChunkOut(BaseModel):
    text: str
    score: float
    document_id: str
    file_name: str | None
    page: int | None
    section: str | None
    owner_id: str | None
    visibility: str | None


class IngestRequest(BaseModel):
    path: str = ""                                    # folder relative to the server's data_dir
    force: bool = False
    visibility: Literal["private", "household"] | None = None
    priority: int = Field(default=0, ge=-10, le=10)


# --- dependencies ------------------------------------------------------------

def get_services(request: Request) -> Any:
    return request.app.state.services


Services = Annotated[Any, Depends(get_services)]


def get_conn(services: Services) -> Iterator[sqlite3.Connection]:
    conn = connect(services.ingestion.db_path)
    try:
        yield conn
    finally:
        conn.close()


Conn = Annotated[sqlite3.Connection, Depends(get_conn)]
ApiKeyHeader = Annotated[str | None, Header(alias="X-API-Key")]
ActingAsHeader = Annotated[str | None, Header(alias="X-Acting-As")]


def reader(conn: Conn, key: ApiKeyHeader = None, acting_as: ActingAsHeader = None) -> Principal:
    return resolve(conn, key, acting_as, write=False)


def writer(conn: Conn, key: ApiKeyHeader = None, acting_as: ActingAsHeader = None) -> Principal:
    return resolve(conn, key, acting_as, write=True)


Reader = Annotated[Principal, Depends(reader)]
Writer = Annotated[Principal, Depends(writer)]

router = APIRouter()


# --- endpoints ---------------------------------------------------------------

@router.get("/health")
def health(services: Services) -> dict[str, Any]:
    try:
        connect(services.ingestion.db_path).close()
        db_ok = True
    except Exception:  # noqa: BLE001
        db_ok = False
    store_ok = bool(services.store is not None and services.store.healthy())
    return {"status": "ok" if db_ok and store_ok else "degraded", "db": db_ok, "vector_store": store_ok}


@router.get("/documents")
def documents(p: Reader, services: Services) -> dict[str, Any]:
    docs = list_visible_documents(services.ingestion, p.subject.id)
    return {"documents": [
        {"id": d.id, "file_name": d.file_name, "owner_id": d.owner_id, "visibility": d.visibility,
         "status": d.status, "error": d.error, "updated_at": d.updated_at, "own": d.owner_id == p.subject.id}
        for d in docs
    ]}


@router.post("/retrieve")
def retrieve(req: RetrieveRequest, p: Reader, services: Services) -> dict[str, list[ChunkOut]]:
    hits = services.retriever.retrieve(req.query, p.subject.id, req.k)
    return {"chunks": [
        ChunkOut(text=h.chunk.text, score=h.score, document_id=h.chunk.doc_id, page=h.chunk.page,
                 section=h.chunk.section, file_name=h.chunk.metadata.get("file_name"),
                 owner_id=h.chunk.metadata.get("owner_id"), visibility=h.chunk.metadata.get("visibility"))
        for h in hits
    ]}


@router.post("/ingest", status_code=status.HTTP_202_ACCEPTED)
def ingest(req: IngestRequest, p: Writer, conn: Conn, services: Services) -> dict[str, str]:
    try:
        jobs.resolve_job_path(services.ingestion.data_dir, req.path)
    except ValueError as e:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(e)) from None
    job_id = jobs.enqueue(conn, p.actor.id, p.subject.id,
                          {"path": req.path, "force": req.force, "visibility": req.visibility}, req.priority)
    if services.worker is not None:
        services.worker.notify()
    return {"job_id": job_id, "status": "queued"}


@router.get("/ingest/{job_id}")
def job_status(job_id: str, p: Reader, conn: Conn) -> dict[str, Any]:
    found = jobs.get_job(conn, job_id)
    if found is None or p.subject.id not in (found[0]["requested_by"], found[0]["acting_as"]):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such job")
    job, items = found
    return {
        **{k: job[k] for k in ("id", "status", "priority", "attempts", "error", "created_at", "started_at",
                               "finished_at", "requested_by", "acting_as")},
        "items": [{"document_id": i["document_id"], "file_name": i["file_name"], "status": i["status"],
                   "error": i["error"]} for i in items],
    }
