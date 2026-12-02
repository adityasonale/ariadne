# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project state

- **Goal: return relevant chunks with their scores, nothing more.** There is deliberately no generation/LLM stage; do not add one. The final output is a ranked list of `RetrievedChunk`s.
- `src/` is the `ariadne` package (installed as the `src` package): ingestion, chunking, embedding, store, indexing, retrieval, eval, api.
- `legacy/` is the old LangChain + Chroma pipeline, kept for reference only; nothing imports it.
- The main entry point is `src/cli.py` (`ariadne` script). `main.py` is a small interactive retrieval loop on top of the new packages (`python main.py --viewer aditya [--k 4] [--reindex]`).
- `README.md` is current: user-facing overview of the pipeline, users/access model and CLI.

## Commands

```bash
pip install -r requirements.txt  # CUDA torch (cu130, this machine: RTX 4060) + `-e .[all]`
# dependency versions live in pyproject.toml; extras: ingest (docling), index (chunking/embedding/qdrant), api (fastapi)
ariadne users list
ariadne keys list [user]
ariadne keys revoke <key_id>

ariadne db migrate                                    # create/upgrade data/rag.db (connect() refuses an outdated schema)
ariadne users add aditya --role admin                 # or: python -m src.cli ...
ariadne users add karen --kind machine
ariadne users delegate karen mom                      # karen may act for mom
ariadne keys create karen --label prod                # API key, printed once
ariadne ingest --owner mom --as karen [--data-dir D] [--visibility household] [--force] [--index]
ariadne index                                         # sync Qdrant with ingested documents
ariadne retrieve "query" --viewer aditya [-k 5]
ariadne eval --viewer aditya [--golden data/eval/golden.jsonl] [-k 5] [--details]
ariadne serve [--host --port]                         # API + background ingestion worker
```

Qdrant is expected at `localhost:6333` (shared `qdrant/qdrant:v1.17.1` server; keep `qdrant-client` <1.18). Set `ARIADNE_QDRANT__URL` to a directory path for embedded on-disk mode, or `:memory:`, when no server is running.

Tests use stdlib `unittest` (pytest is not installed). They need no models and no Qdrant server: they use fakes from `tests/helpers.py` and in-memory Qdrant. The one Docling-structure test uses the cached bge tokenizer and skips if it is unavailable.

```bash
python -m unittest                                                    # all
python -m unittest tests.test_api                                     # one module
python -m unittest tests.test_store.StoreTest.test_copy_and_delete    # one test
```

## Configuration

`src/config.py` holds one typed `Settings` (pydantic-settings) with sections ingestion, embedding, chunking, qdrant, retrieval, api, eval. Override any field with `ARIADNE_<SECTION>__<FIELD>`, e.g. `ARIADNE_INGESTION__DEVICE=cuda`, as a real environment variable or in `.env` at the project root (gitignored; template `.env.example`; real env vars win). On this machine `.env` points the embedder, reranker and Docling (`ingestion.artifacts_path`, folders named `<org>--<repo>`) at local copies in `D:/models`. Changing the embedder value, even from a Hugging Face id to a path of the same model, changes the index fingerprint and re-embeds everything. Defaults:
- data: `data/raw/` (sources, recursive), `data/parsed/` (parse cache), `data/rag.db`. `data/` is gitignored.
- models: embedder `BAAI/bge-base-en-v1.5` (768-dim, query instruction prefix on queries only), reranker `BAAI/bge-reranker-v2-m3` (fp16 on CUDA, max 512 tokens). Both load lazily, by Hugging Face id unless `.env` gives a local path.
- chunking: 480 tokens, counted with the embedder's tokenizer unless `chunking.tokenizer` is set.

## Architecture

### Black-box packages

Every package in `src/` exposes exactly one public module, `src/<pkg>/interface.py`. Its `__init__.py` re-exports it (`from .interface import *` plus `__all__`). Code outside a package imports only `src.<pkg>`, never `src.<pkg>.<module>`. `tests/test_boundaries.py` enforces this. The shared kernel is open to all packages: `src/config.py`, `src/db.py` (connections plus migration runner), `src/models.py` (`Document` → `Chunk` → `RetrievedChunk`), and `src/users.py` (principals, delegation, API keys, permission rules).

Facades take their collaborators in the constructor, so tests inject fakes. Each package also has a `create_*(settings)` factory for production wiring. To keep one model in memory, `create_indexer` and `create_retriever` accept a shared `embedder`/`store`; `api.create_services` does this.

Data flow: **ingestion** (folder → parsed blobs + document rows) → **indexing** (chunking + embedding → store) → **retrieval** (embedding + store + reranker) → **api** / **eval**.

### Ownership and authorization (`migrations/`, `src/users.py`)

Users are humans or machines; machines always have role `service`. Machine clients (Karen, Veronica, the CLI) act for humans only through explicit `delegations` rows. There are two rules:
- `require_can_act_for`: writes. Guests are refused, and acting for someone else needs a delegation (admins included).
- `require_can_read_as`: reads. Guests may read as themselves.

Every write goes to `audit_log` (`actor_id` = caller, `acting_as` = whose authority). The API authenticates with `X-API-Key`; only the sha256 of each key is stored. `X-Acting-As: <user>` makes that user the subject of the request.

### Ingestion (`src/ingestion/`)

Parsed content is deduplicated by the sha256 of the source bytes:
- **Blobs** (`blobs` table plus `data/parsed/<hash>.json` and `.native.json`) are owner-agnostic. `.native.json` is the Docling dict, used later for structure-aware chunking.
- **Documents** (`documents` table) are per-owner rows pointing to a blob, with `visibility` (`private`/`household`) and `status`.

Incremental skip rules, cheapest first:
1. Same size and mtime, and parsed with the current parser fingerprint: skip.
2. Same content hash: update metadata only.
3. Content already parsed (from any owner's copy): link to that blob.

A failure is recorded and retried on the next run. Documents whose files vanished from the folder are marked deleted. The cache file is written before the blob row.

### Indexing (`src/indexing/`, table `index_state`)

`Indexer.sync()` compares `ingestion.list_indexable_documents()` (status ok, all owners) against `index_state`:
- Unchanged: skip.
- Visibility changed: payload update only.
- The same `(content_hash, fingerprint)` is already indexed for another document: copy its vectors (no re-embedding).
- Otherwise: chunk, embed and put.

It removes points for documents that are no longer ok. The fingerprint is `chunker.fingerprint|embedder.fingerprint`, so changing any setting re-indexes everything. Bump `VERSION` in `chunking/interface.py` or `embedding/sparse.py` when that logic changes. A newly created collection clears `index_state`.

### Store (`src/store/`)

One Qdrant collection. Each point is a chunk of a *document* (not a blob), with a uuid5 id over `document_id:index`. It has named vectors `dense` (cosine) and `sparse` (Qdrant applies IDF) and carries the document's `owner_id`/`visibility` in the payload. Search runs a dense prefetch and a sparse prefetch, both filtered to `owner_id = viewer OR visibility = household`, fused with RRF on the server. A dimension mismatch with an existing collection is an error; switch `qdrant.collection` instead.

### Embedding and chunking

- Sparse vectors are BM25-style with hashed terms (blake2b → uint32, no vocabulary). Documents get tf saturation; queries get weight 1 per term.
- Chunking uses Docling `HybridChunker` on the native dict, giving heading path → `Chunk.section` and page → `Chunk.page`. First, `merge_epigraphs` (`chunking/docling_chunker.py`) turns epigraphs that Docling labelled as headings (chapter-opening quotes) back into text, and splits `Title "quote…"` headings, keeping the title. Plain text (no native) is packed paragraph → sentence → word to the token budget.
- `Chunk.embed_text` (section + text) is what gets embedded and reranked.

### Retrieval (`src/retrieval/`)

1. Embed the query, dense and sparse.
2. Run hybrid search for a candidate pool of `min(max(candidates, candidates_per_k × k), max_candidates)`, never below k (defaults: 40, 3, 300). The pool grows with k so the reranker still selects from more than k chunks.
3. Drop hits whose document is no longer readable per SQLite (deleted, or made private since the last sync). Then dedupe the same `(content_hash, chunk index)`, keeping the viewer's own copy.
4. Rerank with the cross-encoder (`bge-reranker-v2-m3`, sigmoid scores, 0–1) and return the top k.

Retrieval checks that the viewer is active. *Who may retrieve as the viewer* is the caller's check.

### API (`src/api/`)

Endpoints: `/health` (no auth), `GET /documents`, `/retrieve`, and `POST /ingest` → 202 job. `path` is relative to `data_dir` and must stay inside it. `GET /ingest/{job_id}` returns the job.

Single-document changes go through ingestion (`src/ingestion/manage.py`), for the document's owner or their delegate:
- `POST /documents` (multipart, one file): `save_upload` stores it at `uploads_dir/<owner id>/<name>` (atomic write via a dot-prefixed temp file) and creates a `pending` document row immediately. The returned job has params `{"files": [name]}`; the worker ingests just those files (`ingest(..., files=)`, no missing-file deletion). A same-name upload gets 409 unless `replace`, which keeps the document id. The size limit is checked on Content-Length (middleware) and again while copying.
- `DELETE /documents/{id}` marks the document deleted and unlinks its source file if it is under `data_dir` or `uploads_dir`. `PATCH /documents/{id}` sets visibility. Both call `worker.request_sync()`.
- The documents table is authoritative. `Retriever` drops hits that `readable_document_ids` no longer allows, so a delete or a switch to private applies before Qdrant syncs.

One worker thread drains `jobs`, ordered by priority, then the owner served least recently (millisecond `started_at`), then oldest. Each job runs `ingest` followed by `Indexer.sync`, and writes `job_items`. Jobs left `running` after a crash are re-queued at startup. Routes read their services from `request.app.state.services`. Keep FastAPI dependency aliases at module level: with `from __future__ import annotations`, FastAPI can't resolve function-local ones.

## Conventions

- SQLite: always open connections through `src.db.connect()`, which sets foreign keys, WAL, busy_timeout and `check_same_thread=False`, and checks the schema version. Helper modules (`ingestion/records.py`, `indexing/state.py`) don't commit; callers wrap them in `with conn:`.
- Use `INSERT ... ON CONFLICT DO UPDATE`, never `INSERT OR REPLACE`, on rows that others reference by FK: REPLACE deletes the row first.
- Schema changes go in a new `migrations/NNNN_name.sql` that ends with `PRAGMA user_version = N;`. Tests call `migrate()`.
- IDs are application-generated uuid4 text. Timestamps are ISO-8601 UTC text.
