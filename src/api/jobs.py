"""Background ingestion jobs: the API enqueues, one worker thread drains the `jobs` table.

Order: higher priority first; then the owner served least recently (so one owner's bulk upload can't starve
another's); then oldest. Each job ingests a folder for its owner and then syncs the vector index.
Jobs left 'running' by a crash are re-queued when the worker starts.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import uuid
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

from src.config import IngestionConfig
from src.db import connect

log = logging.getLogger(__name__)

_NOW = "strftime('%Y-%m-%dT%H:%M:%SZ', 'now')"
_NOW_MS = "strftime('%Y-%m-%dT%H:%M:%fZ', 'now')"
_MAX_ERROR = 2000


def resolve_job_path(data_dir: Path, relative: str) -> Path:
    """`relative` (to data_dir) as an absolute directory inside data_dir, or ValueError."""
    base = data_dir.resolve()
    target = (base / relative).resolve()
    if not target.is_relative_to(base):
        raise ValueError("path must stay inside the data directory")
    if not target.is_dir():
        raise ValueError(f"not a directory: {relative or '.'}")
    return target


def enqueue(conn: sqlite3.Connection, requested_by: str, acting_as: str, params: dict[str, Any],
            priority: int = 0) -> str:
    job_id = str(uuid.uuid4())
    with conn:
        conn.execute("INSERT INTO jobs (id, requested_by, acting_as, priority, params) VALUES (?, ?, ?, ?, ?)",
                     (job_id, requested_by, acting_as, priority, json.dumps(params)))
        conn.execute(
            "INSERT INTO audit_log (actor_id, acting_as, action, target_type, target_id, detail) "
            "VALUES (?, ?, 'job.create', 'job', ?, ?)",
            (requested_by, None if acting_as == requested_by else acting_as, job_id, json.dumps(params)),
        )
    return job_id


def get_job(conn: sqlite3.Connection, job_id: str) -> tuple[sqlite3.Row, list[sqlite3.Row]] | None:
    job = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if job is None:
        return None
    items = conn.execute(
        """SELECT ji.*, d.file_name FROM job_items ji JOIN documents d ON d.id = ji.document_id
           WHERE ji.job_id = ? ORDER BY d.file_name""", (job_id,),
    ).fetchall()
    return job, items


def requeue_interrupted(conn: sqlite3.Connection) -> int:
    with conn:
        return conn.execute("UPDATE jobs SET status = 'queued', started_at = NULL WHERE status = 'running'").rowcount


def claim_next(conn: sqlite3.Connection) -> sqlite3.Row | None:
    with conn:
        row = conn.execute(
            """SELECT id FROM jobs j WHERE status = 'queued'
               ORDER BY priority DESC,
                        (SELECT MAX(started_at) FROM jobs p WHERE p.acting_as = j.acting_as),
                        created_at
               LIMIT 1"""
        ).fetchone()
        if row is None:
            return None
        claimed = conn.execute(   # millisecond started_at: fairness compares owners' last start times
            f"UPDATE jobs SET status = 'running', started_at = {_NOW_MS}, attempts = attempts + 1 "
            "WHERE id = ? AND status = 'queued'", (row["id"],),
        ).rowcount
    if not claimed:
        return None
    return conn.execute("SELECT * FROM jobs WHERE id = ?", (row["id"],)).fetchone()


def _finish(conn: sqlite3.Connection, job_id: str, status: str, error: str | None) -> None:
    with conn:
        conn.execute(f"UPDATE jobs SET status = ?, error = ?, finished_at = {_NOW} WHERE id = ?",
                     (status, error[:_MAX_ERROR] if error else None, job_id))


IngestFn = Callable[..., Any]     # signature of src.ingestion.ingest


class Worker:
    """Runs queued jobs one at a time on a daemon thread."""

    def __init__(self, config: IngestionConfig, ingest: IngestFn, sync_index: Callable[[], Any] | None,
                 poll_s: float):
        self.config, self.ingest, self.sync_index, self.poll_s = config, ingest, sync_index, poll_s
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        with closing(connect(self.config.db_path)) as conn:
            n = requeue_interrupted(conn)
        if n:
            log.warning("Re-queued %d interrupted job(s)", n)
        self._thread = threading.Thread(target=self._loop, name="ingest-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout)

    def notify(self) -> None:
        self._wake.set()

    def run_pending(self) -> int:
        """Run queued jobs until none are left. Returns how many ran."""
        ran = 0
        while not self._stop.is_set():
            with closing(connect(self.config.db_path)) as conn:
                job = claim_next(conn)
                if job is None:
                    return ran
                self._run(conn, job)
            ran += 1
        return ran

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.run_pending()
            except Exception:  # keep the worker alive whatever happens
                log.exception("Ingestion worker error")
            self._wake.wait(self.poll_s)
            self._wake.clear()

    def _run(self, conn: sqlite3.Connection, job: sqlite3.Row) -> None:
        params = json.loads(job["params"] or "{}")
        log.info("Job %s: ingest %r for %s", job["id"], params.get("path", ""), job["acting_as"])
        try:
            folder = resolve_job_path(self.config.data_dir, params.get("path", ""))
            report = self.ingest(
                self.config.model_copy(update={"data_dir": folder}), owner=job["acting_as"],
                ingested_by=job["requested_by"], visibility=params.get("visibility"), force=params.get("force", False),
            )
            self._record_items(conn, job["id"], report)
            index_error = None
            if self.sync_index is not None:
                try:
                    self.sync_index()
                except Exception as e:  # parsed fine; indexing can be retried by the next job or `ragpipe index`
                    log.exception("Index sync failed after job %s", job["id"])
                    index_error = f"index sync failed: {type(e).__name__}: {e}"
            errors = [f"{p}: {e}" for p, e in report.failed.items()] + ([index_error] if index_error else [])
            _finish(conn, job["id"], "failed" if index_error else "done", "\n".join(errors) or None)
        except Exception as e:
            log.exception("Job %s failed", job["id"])
            _finish(conn, job["id"], "failed", f"{type(e).__name__}: {e}")

    @staticmethod
    def _record_items(conn: sqlite3.Connection, job_id: str, report: Any) -> None:
        status = {**{p: "done" for p in report.parsed}, **{p: "skipped" for p in report.skipped + report.reused},
                  **{p: "failed" for p in report.failed}}
        with conn:
            for path, doc_id in report.document_ids.items():
                conn.execute(
                    "INSERT OR REPLACE INTO job_items (job_id, document_id, status, error) VALUES (?, ?, ?, ?)",
                    (job_id, doc_id, status.get(path, "done"), report.failed.get(path)),
                )
