"""HTTP endpoints. All but /health need `X-API-Key`; `X-Acting-As: <user>` acts for a delegating user.
Services come from `request.app.state.services` (set by create_app)."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Request, UploadFile, status
from pydantic import BaseModel, Field

from src.api import jobs
from src.api.auth import Principal, resolve
from src.db import connect
from src.ingestion import (DocumentRecord, SourceFileError, UnsupportedFileType, UploadTooLarge, delete_document,
                           list_visible_documents, save_upload, set_visibility)

Visibility = Literal["private", "household"]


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
    visibility: Visibility | None = None
    priority: int = Field(default=0, ge=-10, le=10)


class DocumentPatch(BaseModel):
    visibility: Visibility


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

# multipart form fields of POST /documents
UploadField = Annotated[UploadFile, File()]
VisibilityField = Annotated[Visibility | None, Form()]
ReplaceField = Annotated[bool, Form()]
PriorityField = Annotated[int, Form(ge=-10, le=10)]

_ERRORS: list[tuple[type[Exception], int]] = [   # first match wins: subclasses before their bases
    (UploadTooLarge, status.HTTP_413_REQUEST_ENTITY_TOO_LARGE),
    (UnsupportedFileType, status.HTTP_415_UNSUPPORTED_MEDIA_TYPE),
    (FileExistsError, status.HTTP_409_CONFLICT),
    (SourceFileError, status.HTTP_409_CONFLICT),
    (LookupError, status.HTTP_404_NOT_FOUND),
    (PermissionError, status.HTTP_403_FORBIDDEN),
    (ValueError, status.HTTP_400_BAD_REQUEST),
]


def _http_error(e: Exception) -> HTTPException:
    code = next(c for t, c in _ERRORS if isinstance(e, t))
    return HTTPException(code, str(e))


_HANDLED = tuple(t for t, _ in _ERRORS)


def _document_out(d: DocumentRecord, subject_id: str) -> dict[str, Any]:
    return {"id": d.id, "file_name": d.file_name, "owner_id": d.owner_id, "visibility": d.visibility,
            "status": d.status, "error": d.error, "updated_at": d.updated_at, "own": d.owner_id == subject_id}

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
    return {"documents": [_document_out(d, p.subject.id) for d in docs]}


@router.post("/documents", status_code=status.HTTP_202_ACCEPTED)
def upload_document(p: Writer, conn: Conn, services: Services, file: UploadField,
                    visibility: VisibilityField = None, replace: ReplaceField = False,
                    priority: PriorityField = 0) -> dict[str, Any]:
    """Store one file for the subject as a `pending` document and queue a job that parses and indexes it."""
    try:
        doc = save_upload(services.ingestion, p.subject.id, p.actor.id, file.filename or "", file.file,
                          visibility, replace, services.max_upload_bytes)
    except _HANDLED as e:
        raise _http_error(e) from None
    job_id = jobs.enqueue(conn, p.actor.id, p.subject.id, {"files": [doc.file_name]}, priority)
    if services.worker is not None:
        services.worker.notify()
    return {"job_id": job_id, "status": "queued", "document": _document_out(doc, p.subject.id)}


@router.patch("/documents/{document_id}")
def update_document(document_id: str, req: DocumentPatch, p: Writer, services: Services) -> dict[str, Any]:
    try:
        doc = set_visibility(services.ingestion, document_id, req.visibility, p.subject.id, p.actor.id)
    except _HANDLED as e:
        raise _http_error(e) from None
    if services.worker is not None:
        services.worker.request_sync()
    return _document_out(doc, p.subject.id)


@router.delete("/documents/{document_id}")
def remove_document(document_id: str, p: Writer, services: Services) -> dict[str, Any]:
    try:
        doc, removed = delete_document(services.ingestion, document_id, p.subject.id, p.actor.id)
    except _HANDLED as e:
        raise _http_error(e) from None
    if services.worker is not None:
        services.worker.request_sync()
    return {"id": doc.id, "status": doc.status, "source_removed": removed}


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
