# Ariadne

A local, multi-user retrieval pipeline for your own documents (built with 10-K filings in mind). Ask a question and get back the most relevant passages from your files, each with a relevance score, source file, page and section. Parsing, embedding, search and reranking run on your machine.

There is no answer generation: the pipeline's output is ranked chunks with scores. Clients such as Karen can pass these to their own LLM if they want written answers. Several people can share one install, and assistants can work on someone's behalf without seeing anyone else's private documents.

## How it works

```
Source files (pdf, docx, pptx, xlsx, html, md, csv, images, txt)
      │
      ▼
  Ingestion     Docling parses each file once (deduplicated by content hash; unchanged files skipped)
      │         → per-owner document records (private or household) in SQLite
      ▼
  Indexing      Chunking   structure-aware: heading path + page per chunk, ≤480 tokens
      │         Embedding  dense (bge-base-en-v1.5) + sparse keyword vectors (BM25-style)
      │         → Qdrant; only new or changed documents are processed
      ▼
  Retrieval     hybrid search (dense + keyword, fused with RRF), limited to what the user may see
      │         → cross-encoder reranking (bge-reranker-v2-m3)
      ▼
  Output        top k chunks: text, score (0–1), source file, page, section
                via CLI · HTTP API · evaluation
```

Each stage is a self-contained package in `src/` with one public interface file (`src/<package>/interface.py`). Stages talk to each other only through those interfaces.

## Users and access

- **Users** are people (`human`) or programs (`machine`, e.g. Karen).
- Each document has an **owner** and a **visibility**: `private` (owner only) or `household` (everyone).
- A machine acts for a person only if that person has **delegated** to it (`ariadne users delegate karen mom`).
- **Guests** can search but can't add documents.
- Every change is recorded in an audit log: who did it, and on whose behalf.

## Setup

**Requirements:** Python 3.10+, and a [Qdrant](https://qdrant.tech) 1.17 server at `localhost:6333`:

```bash
docker run -d -p 6333:6333 -v qdrant_data:/qdrant/storage qdrant/qdrant:v1.17.1
```

**Install** (the requirements file installs CUDA torch first, then this package with all extras):

```bash
python -m venv .venv && .venv\Scripts\activate        # source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
```

For a different CUDA version, or for CPU/Apple Silicon, edit the torch lines in `requirements.txt` first. Models download from Hugging Face on first use.

**Create the database and users:**

```bash
ariadne db migrate
ariadne users add aditya --role admin
ariadne users add mom
ariadne users add karen --kind machine
ariadne users delegate karen mom
```

## Usage

```bash
# Put files under data/raw/ (one folder per person works well), then ingest and index
ariadne ingest --owner aditya --data-dir data/raw/aditya --index
ariadne ingest --owner mom --as karen --data-dir data/raw/mom --visibility household --index

# Search
ariadne retrieve "What was EBITDA in 2023?" --viewer aditya -k 5
python main.py --viewer aditya            # interactive query loop

# Measure retrieval quality against a golden set
ariadne eval --viewer aditya --golden data/eval/golden.jsonl --details
```

Rerunning `ingest`/`index` is cheap: unchanged files are skipped, and identical files owned by different people are parsed and embedded only once.

**Golden set format** (`data/eval/golden.jsonl`, one question per line):

```json
{"question": "How much cash did Acme have at the end of 2023?", "relevant": [{"file_name": "acme-10k.pdf", "page": 41, "contains": "4.2 billion"}]}
```

## HTTP API

```bash
ariadne keys create karen --label prod     # prints the key once
ariadne serve                              # http://127.0.0.1:8000, docs at /docs
```

Send `X-API-Key: <key>` on every request. Add `X-Acting-As: <user>` to act for someone who has delegated to you.

| Endpoint | |
|---|---|
| `GET /health` | database and vector store status (no key needed) |
| `GET /documents` | documents you can see |
| `POST /documents` | upload one file (multipart: `file`, optional `visibility`, `replace`, `priority`) → background job plus the new document, `pending` until parsed |
| `PATCH /documents/{id}` | `{"visibility": "household"}` → the document; owner (or their delegate) only |
| `DELETE /documents/{id}` | delete a document; owner (or their delegate) only |
| `POST /retrieve` | `{"query": "...", "k": 5}` → top chunks |
| `POST /ingest` | `{"path": "mom", "visibility": "household"}` → background job; `path` is relative to `data/raw` |
| `GET /ingest/{job_id}` | job status, per file |

```bash
curl -X POST localhost:8000/retrieve -H "X-API-Key: $KEY" -H "X-Acting-As: mom" \
     -H "Content-Type: application/json" -d '{"query": "when does the warranty expire"}'
curl -X POST localhost:8000/documents -H "X-API-Key: $KEY" -H "X-Acting-As: mom" \
     -F file=@warranty.pdf -F visibility=household
```

Uploads are stored in `data/uploads/<owner id>/`, limited to 200 MB (`ARIADNE_API__MAX_UPLOAD_MB`). Uploading a name that already exists is refused unless `replace=true`, which keeps the document id and re-parses the new content.

Deleting a document also deletes its source file if that file is in `data/raw` or `data/uploads`, so it doesn't come back on the next ingest. A file elsewhere (ingested from the CLI with `--data-dir`) is kept, and ingesting that folder again restores the document. Deletions and visibility changes apply to the very next search. The vector index catches up in the background.

## Configuration

Defaults live in [src/config.py](src/config.py). You can override any setting with an environment variable named `ARIADNE_<SECTION>__<FIELD>`, or put the same lines in a `.env` file at the project root (copy [.env.example](.env.example)). Use `.env` for machine-specific values such as local model folders:

| Variable | Default |
|---|---|
| `ARIADNE_INGESTION__DATA_DIR` | `data/raw` |
| `ARIADNE_INGESTION__DEVICE` | `auto` (cuda → mps → cpu) |
| `ARIADNE_EMBEDDING__MODEL` | `BAAI/bge-base-en-v1.5` |
| `ARIADNE_RETRIEVAL__RERANKER` | `BAAI/bge-reranker-v2-m3` |
| `ARIADNE_QDRANT__URL` | `http://localhost:6333`; a folder path runs Qdrant embedded, without a server |
| `ARIADNE_QDRANT__COLLECTION` | `ariadne_chunks` |
| `ARIADNE_INGESTION__ARTIFACTS_PATH` | none: Docling downloads its models; set to a folder of pre-downloaded `<org>--<repo>` model folders |

Changing the embedding model or chunk size triggers a full re-index on the next `ariadne index`. A model with a different vector size needs a new collection name.

## Development

```bash
python -m unittest              # no models or Qdrant server needed
```

`legacy/` holds the original LangChain + Chroma version of this project, kept for reference.
