"""Changes to documents made through the API: uploads, deletion, visibility.

Uploads are stored at <uploads_dir>/<owner id>/<file name> and registered as `pending` documents at once, so the
caller gets a document id before the ingestion job parses the file (`ingest(..., files=[name])`).

Deleting a document also removes its source file when the server manages it (it lies under data_dir or
uploads_dir); otherwise the next ingest of its folder would bring it back. Parsed blobs are kept: they are shared
by content and make a re-upload free.

The documents table is authoritative: retrieval checks it for every hit, so a deletion or a switch to private
applies to the next query even before the vector index has caught up.
"""

from __future__ import annotations

import os
import sqlite3
import uuid
from contextlib import closing
from pathlib import Path
from typing import BinaryIO

from src.config import IngestionConfig
from src.db import connect
from src.ingestion import records
from src.ingestion.docling_parser import SUPPORTED_EXTENSIONS
from src.users import User, audit, get_user, require_can_act_for

VISIBILITIES = ("private", "household")
_COPY_BLOCK = 1 << 20  # 1 MiB
_FORBIDDEN_CHARS = set('<>:"/\\|?*') | {chr(i) for i in range(32)}
_RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


class UnsupportedFileType(ValueError):
    pass


class UploadTooLarge(ValueError):
    pass


class SourceFileError(Exception):
    """The source file couldn't be written or removed (e.g. in use); nothing was changed."""


def upload_dir(config: IngestionConfig, owner_id: str) -> Path:
    return config.uploads_dir / owner_id


def clean_file_name(name: str) -> str:
    """The client's file name reduced to a safe base name, or ValueError / UnsupportedFileType."""
    base = name.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if (not base or base.startswith(".") or base.endswith(".") or len(base.encode("utf-8")) > 255
            or any(c in _FORBIDDEN_CHARS for c in base) or base.split(".")[0].upper() in _RESERVED_NAMES):
        raise ValueError(f"invalid file name: {name!r}")
    suffix = Path(base).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileType(f"unsupported file type: {suffix or '(none)'}")
    return base


def save_upload(
    config: IngestionConfig, owner: str, ingested_by: str | None, file_name: str, data: BinaryIO,
    visibility: str | None = None, replace: bool = False, max_bytes: int | None = None,
) -> sqlite3.Row:
    """Store an uploaded file for `owner` and return its document row (new ones are `pending`).

    An existing live upload with the same name is a FileExistsError unless `replace`; replacing keeps the
    document id, and the next ingest re-parses the new content. `visibility`, when given, is applied either way.
    """
    if visibility is not None and visibility not in VISIBILITIES:
        raise ValueError(f"visibility must be one of {VISIBILITIES}")
    name = clean_file_name(file_name)
    with closing(connect(config.db_path)) as conn:
        owner_u, actor = _authorize(conn, owner, ingested_by)
        folder = upload_dir(config, owner_u.id)
        folder.mkdir(parents=True, exist_ok=True)
        folder = folder.resolve()
        target = folder / _existing_spelling(folder, name)
        existing = records.live_document(conn, owner_u.id, str(target))
        if existing is not None and not replace:
            raise FileExistsError(f"{target.name} already exists (document {existing['id']}); pass replace")

        tmp = folder / f".{uuid.uuid4().hex}.part"   # dot-prefixed: folder scans ignore it
        try:
            size = _copy(data, tmp, max_bytes)
            os.replace(tmp, target)
        except OSError as e:
            raise SourceFileError(f"could not store {target.name}: {e}") from e
        finally:
            tmp.unlink(missing_ok=True)

        st = target.stat()
        with conn:
            if existing is None:
                doc_id = records.save_document(
                    conn, None, owner_id=owner_u.id, ingested_by=actor.id, file_name=target.name,
                    source_uri=str(target), size=st.st_size, mtime_ns=st.st_mtime_ns, status="pending",
                    visibility=visibility,
                )
            else:   # leave size/mtime alone so the ingest sees the file as changed
                doc_id = existing["id"]
                if visibility is not None:
                    records.set_visibility(conn, doc_id, visibility)
            audit(conn, actor.id, owner_u.id, "document.upload", "document", doc_id,
                  {"file_name": target.name, "bytes": size, "replaced": existing is not None})
        return records.get_document(conn, doc_id)


def delete_document(config: IngestionConfig, document_id: str, owner: str,
                    acted_by: str | None = None) -> tuple[sqlite3.Row, bool]:
    """Mark `owner`'s document deleted, removing its source file if the server manages it.
    Returns the row and whether the file was removed."""
    with closing(connect(config.db_path)) as conn:
        owner_u, actor = _authorize(conn, owner, acted_by)
        doc = _owned_document(conn, document_id, owner_u.id)
        source = Path(doc["source_uri"])
        removed = False
        if _is_managed(config, source) and source.exists():
            try:
                source.unlink()
            except OSError as e:
                raise SourceFileError(f"could not remove {source.name}: {e}") from e
            removed = True
        with conn:
            records.mark_deleted(conn, doc["id"])
            audit(conn, actor.id, owner_u.id, "document.delete", "document", doc["id"],
                  {"reason": "requested", "source_removed": removed})
        return records.get_document(conn, doc["id"]), removed


def set_visibility(config: IngestionConfig, document_id: str, visibility: str, owner: str,
                   acted_by: str | None = None) -> sqlite3.Row:
    if visibility not in VISIBILITIES:
        raise ValueError(f"visibility must be one of {VISIBILITIES}")
    with closing(connect(config.db_path)) as conn:
        owner_u, actor = _authorize(conn, owner, acted_by)
        doc = _owned_document(conn, document_id, owner_u.id)
        if doc["visibility"] != visibility:
            with conn:
                records.set_visibility(conn, doc["id"], visibility)
                audit(conn, actor.id, owner_u.id, "document.visibility", "document", doc["id"],
                      {"from": doc["visibility"], "to": visibility})
        return records.get_document(conn, doc["id"])


# --- helpers -----------------------------------------------------------------

def _authorize(conn: sqlite3.Connection, owner: str, actor: str | None) -> tuple[User, User]:
    owner_u = get_user(conn, owner)
    actor_u = get_user(conn, actor or owner)
    require_can_act_for(conn, actor_u, owner_u)
    return owner_u, actor_u


def _owned_document(conn: sqlite3.Connection, document_id: str, owner_id: str) -> sqlite3.Row:
    """The live document, if `owner_id` owns it. LookupError when the owner can't see it at all,
    PermissionError when they can see it (household) but don't own it."""
    doc = records.get_document(conn, document_id)
    visible = doc is not None and doc["status"] != "deleted" and (
        doc["owner_id"] == owner_id or (doc["visibility"] == "household" and doc["status"] == "ok"))
    if not visible:
        raise LookupError("No such document")
    if doc["owner_id"] != owner_id:
        raise PermissionError("Only the document's owner can change it")
    return doc


def _is_managed(config: IngestionConfig, path: Path) -> bool:
    return any(path.is_relative_to(root.resolve()) for root in (config.data_dir, config.uploads_dir))


def _existing_spelling(folder: Path, name: str) -> str:
    """On case-insensitive file systems, the spelling of an existing file with the same name."""
    key = os.path.normcase(name)
    for p in folder.iterdir():
        if os.path.normcase(p.name) == key:
            return p.name
    return name


def _copy(data: BinaryIO, dest: Path, max_bytes: int | None) -> int:
    n = 0
    with dest.open("xb") as out:
        while block := data.read(_COPY_BLOCK):
            n += len(block)
            if max_bytes is not None and n > max_bytes:
                raise UploadTooLarge(f"file exceeds {max_bytes} bytes")
            out.write(block)
    return n
