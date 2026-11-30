-- 0002_index_jobs: what is in the vector store, and job parameters for API-submitted ingestion.

-- One row per document whose chunks are in the vector store, and what produced them.
-- The indexer compares this with `documents` to decide what to (re)index or remove.
CREATE TABLE index_state (
    document_id  TEXT PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
    content_hash TEXT NOT NULL,
    fingerprint  TEXT NOT NULL,                               -- chunker + embedder settings
    visibility   TEXT NOT NULL CHECK (visibility IN ('private', 'household')),
    n_chunks     INTEGER NOT NULL,
    indexed_at   TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
-- "Has this content already been embedded with these settings?" -> copy vectors instead of re-embedding.
CREATE INDEX index_state_reuse ON index_state(content_hash, fingerprint);

-- What an ingestion job should do: {"path": "<relative to data_dir>", "force": bool, "visibility": ...}
ALTER TABLE jobs ADD COLUMN params TEXT;

PRAGMA user_version = 2;
