# RAG Pipeline

A local Retrieval-Augmented Generation (RAG) pipeline that lets you query your own documents using a locally-running LLM. No external API calls — everything runs on your machine.

## How it works

```
Documents (txt/pdf)
      │
      ▼
  Ingestion          → loads files from ./data
      │
      ▼
  Chunking           → splits text into 500-char overlapping chunks
      │
      ▼
  Indexing           → embeds chunks with all-MiniLM-L6-v2, stores in ChromaDB
      │
      ▼
  [persisted to ./chroma_db — skipped on subsequent runs]
      │
      ▼
  Retrieval          → embeds user query, fetches top-k similar chunks
      │
      ▼
  Generation         → builds prompt with retrieved context, runs Qwen2.5-0.5B-Instruct
      │
      ▼
  Answer (grounded in your documents, with source citations)
```

## Project structure

```
rag-pipeline/
├── main.py              # Entry point — loads LLM, builds/loads index, runs query loop
├── data/                # Drop your .txt or .pdf files here
│   └── sample.txt       # Example knowledge base (Transformer architecture topics)
├── chroma_db/           # Persisted vector store (auto-created on first run)
└── src/
    ├── ingestion.py     # Loads .txt and .pdf files into LangChain Documents
    ├── chunking.py      # Splits documents with RecursiveCharacterTextSplitter
    ├── indexing.py      # Embeds chunks and builds/loads the ChromaDB index
    ├── retrieval.py     # Similarity search against the vector store
    ├── generation.py    # Formats context + prompt, calls the LLM
    └── model.py         # Loads Qwen2.5-0.5B-Instruct via HuggingFace Transformers
```

## Setup

**Models required (local paths, not downloaded automatically):**

| Role | Model | Default path |
|---|---|---|
| LLM | Qwen2.5-0.5B-Instruct | `/models/Instruct/Qwen2.5-0.5B-Instruct` |
| Embeddings | all-MiniLM-L6-v2 | `/models/embedding/all-MiniLM-L6-v2` |

Update the paths in [main.py](main.py) (`MODEL_PATH`) and [src/indexing.py](src/indexing.py) (`EMBD_MODEL_PATH`) if yours differ.

**Install dependencies:**

```bash
pip install langchain langchain-community langchain-text-splitters \
            chromadb sentence-transformers transformers torch pypdf
```

## Usage

1. Put your `.txt` or `.pdf` files in `./data/`
2. Run:
   ```bash
   python main.py
   ```
3. On first run the index is built and persisted to `./chroma_db/`. Subsequent runs load it instantly.
4. Type questions at the prompt. The pipeline retrieves the most relevant chunks and generates a grounded answer with source citations.
5. Type `quit` to exit.

## Key design decisions

- **Local-only** — LLM and embedding model run entirely on-device (MPS/Apple Silicon by default; swap `device_map="mps"` to `"cuda"` or `"cpu"` in [src/model.py](src/model.py)).
- **Grounded answers** — the prompt explicitly instructs the model to answer only from retrieved context and cite sources, reducing hallucination.
- **Persistent index** — ChromaDB is written to disk so documents are only embedded once.
- **Singleton LLM** — `get_llm_service()` in [src/model.py](src/model.py) loads the model once and reuses it across queries.
