-- 0001_initial: users (human + machine), delegation, shared parse blobs, owned documents, jobs, audit.
--
-- SQLite. Foreign keys are enforced only when the connection runs `PRAGMA foreign_keys = ON;`
-- (the migration runner / app must set it on every connection).
-- Timestamps are ISO-8601 UTC text. IDs are application-generated text (e.g. UUIDv7 / ULID).

-- ---------------------------------------------------------------------------
-- Principals: anyone who can act — people and machines (Karen, Veronica, CLI) alike.
-- ---------------------------------------------------------------------------
CREATE TABLE users (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,                         -- 'aditya', 'mom', 'karen', 'cli'
    kind        TEXT NOT NULL CHECK (kind IN ('human', 'machine')),
    role        TEXT NOT NULL CHECK (role IN ('admin', 'member', 'guest', 'service')),
    created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    disabled_at TEXT,
    -- machines are always 'service'; humans never are
    CHECK ((kind = 'machine') = (role = 'service'))
);

-- How a principal authenticates. Only a hash of the key is stored.
CREATE TABLE api_keys (
    id           TEXT PRIMARY KEY,
    user_id      TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    key_hash     TEXT NOT NULL UNIQUE,
    label        TEXT,                                        -- 'karen-prod', 'laptop-cli'
    created_at   TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    last_used_at TEXT,
    revoked_at   TEXT
);
CREATE INDEX api_keys_user ON api_keys(user_id);

-- Who may act on whose behalf. Both columns are users.id (usually delegate = machine).
CREATE TABLE delegations (
    delegate_id  TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    on_behalf_of TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at   TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    PRIMARY KEY (delegate_id, on_behalf_of),
    CHECK (delegate_id <> on_behalf_of)
);
CREATE INDEX delegations_on_behalf_of ON delegations(on_behalf_of);

-- ---------------------------------------------------------------------------
-- Content
-- ---------------------------------------------------------------------------

-- Parsed content, shared and deduplicated by content hash. No owner; never exposed directly.
-- The parse itself lives on disk at <parsed_dir>/<content_hash>.json (+ .native.json).
CREATE TABLE blobs (
    content_hash  TEXT PRIMARY KEY,                           -- sha256 of the source bytes
    size_bytes    INTEGER NOT NULL,
    parser        TEXT NOT NULL,                              -- parser fingerprint, e.g. 'docling-2.154.0:ocr=0:table=accurate'
    pages         INTEGER,
    n_chars       INTEGER,
    parse_seconds REAL,
    parsed_at     TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

-- What a user owns: owner -> blob, plus where it came from and who put it there.
CREATE TABLE documents (
    id              TEXT PRIMARY KEY,
    owner_id        TEXT NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    ingested_by     TEXT NOT NULL REFERENCES users(id) ON DELETE RESTRICT,  -- e.g. karen acting for mom
    content_hash    TEXT REFERENCES blobs(content_hash) ON DELETE RESTRICT, -- NULL until parsed
    file_name       TEXT NOT NULL,
    source_uri      TEXT NOT NULL,                            -- path or URL the file came from
    source_size     INTEGER,                                  -- size + mtime: skip unchanged files without hashing
    source_mtime_ns INTEGER,
    visibility      TEXT NOT NULL DEFAULT 'private' CHECK (visibility IN ('private', 'household')),
    status          TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'ok', 'failed', 'deleted')),
    error           TEXT,
    created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    updated_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    deleted_at      TEXT,
    CHECK ((status = 'ok') <= (content_hash IS NOT NULL)),    -- an ok document always points to a blob
    CHECK ((status = 'deleted') = (deleted_at IS NOT NULL))
);
-- One live document per owner per source; a deleted one may be re-ingested.
CREATE UNIQUE INDEX documents_owner_source ON documents(owner_id, source_uri) WHERE status <> 'deleted';
CREATE INDEX documents_owner_status ON documents(owner_id, status);
CREATE INDEX documents_visibility   ON documents(visibility, status);
CREATE INDEX documents_content_hash ON documents(content_hash);

CREATE TRIGGER documents_touch_updated_at
AFTER UPDATE ON documents
FOR EACH ROW WHEN NEW.updated_at = OLD.updated_at
BEGIN
    UPDATE documents SET updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now') WHERE id = NEW.id;
END;

-- ---------------------------------------------------------------------------
-- Background ingestion work (one GPU worker drains this, fair across owners)
-- ---------------------------------------------------------------------------
CREATE TABLE jobs (
    id           TEXT PRIMARY KEY,
    requested_by TEXT NOT NULL REFERENCES users(id) ON DELETE RESTRICT,  -- the client
    acting_as    TEXT NOT NULL REFERENCES users(id) ON DELETE RESTRICT,  -- the owner
    priority     INTEGER NOT NULL DEFAULT 0,                  -- higher first: interactive > bulk
    status       TEXT NOT NULL DEFAULT 'queued'
                 CHECK (status IN ('queued', 'running', 'done', 'failed', 'cancelled')),
    attempts     INTEGER NOT NULL DEFAULT 0,
    error        TEXT,
    created_at   TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    started_at   TEXT,
    finished_at  TEXT
);
CREATE INDEX jobs_pick      ON jobs(status, priority DESC, created_at);  -- worker's "next job" query
CREATE INDEX jobs_acting_as ON jobs(acting_as, status);

CREATE TABLE job_items (
    job_id        TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    document_id   TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    status        TEXT NOT NULL DEFAULT 'queued'
                  CHECK (status IN ('queued', 'running', 'done', 'skipped', 'failed')),
    parse_seconds REAL,
    error         TEXT,
    PRIMARY KEY (job_id, document_id)
);
CREATE INDEX job_items_document ON job_items(document_id);

-- ---------------------------------------------------------------------------
-- Audit: who did what, through which client
-- ---------------------------------------------------------------------------
CREATE TABLE audit_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    actor_id    TEXT NOT NULL REFERENCES users(id) ON DELETE RESTRICT,   -- who made the call (e.g. karen)
    acting_as   TEXT REFERENCES users(id) ON DELETE RESTRICT,            -- whose authority (e.g. mom); NULL = self
    action      TEXT NOT NULL,                                -- 'document.ingest', 'document.delete', 'apikey.create', ...
    target_type TEXT,                                         -- 'document', 'job', 'user', ...
    target_id   TEXT,
    detail      TEXT,                                         -- JSON
    at          TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
CREATE INDEX audit_actor  ON audit_log(actor_id, at);
CREATE INDEX audit_target ON audit_log(target_type, target_id);

PRAGMA user_version = 1;
