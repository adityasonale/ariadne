"""Interactive retrieval loop: type queries, see the top chunks a user can see.

    python main.py --viewer aditya [--k 4] [--reindex]

For everything else (users, keys, ingestion, eval, the API) use the CLI: `ariadne --help`.
"""

import argparse
import logging

from src.config import get_settings
from src.embedding import create_embedder
from src.indexing import create_indexer
from src.retrieval import create_retriever
from src.store import create_store


def print_results(query, results):
    print(f"\nTop {len(results)} chunks for: '{query}'")
    for i, hit in enumerate(results, start=1):
        chunk = hit.chunk
        print("\n" + "-" * 60)
        print(f"#{i} | Score: {hit.score:.4f} | "
              f"Source: {chunk.metadata.get('file_name', 'unknown')} | "
              f"Page: {chunk.page if chunk.page is not None else '?'} | "
              f"Section: {chunk.section or '-'}")
        print("-" * 60)
        print(chunk.text)


def main():
    parser = argparse.ArgumentParser(description="Retrieve the top-k chunks for a query.")
    parser.add_argument("--viewer", required=True, help="user whose own + household documents are searched")
    parser.add_argument("--k", type=int, default=4, help="number of chunks to return (default: 4)")
    parser.add_argument("--reindex", action="store_true",
                        help="sync the vector index with ingested documents before querying")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    settings = get_settings()
    embedder = create_embedder(settings.embedding)          # one model, shared by indexing and retrieval
    store = create_store(settings.qdrant)

    if args.reindex:
        print("Syncing index...")
        print(create_indexer(settings, embedder=embedder, store=store).sync().summary())
    if store.count() == 0:
        print("The index is empty. Ingest documents (`ariadne ingest --owner <user> --index`) "
              "or rerun with --reindex.")
        return

    print("\n" + "=" * 60)
    print(f"Retrieval ready (viewer={args.viewer}, k={args.k}). Type 'quit' to exit.")
    print("=" * 60)

    retriever = create_retriever(settings, embedder=embedder, store=store)
    while True:
        query = input("\nQuery: ").strip()

        if query.lower() in ("quit", "exit", "q"):
            break
        if not query:
            continue

        print_results(query, retriever.retrieve(query, args.viewer, k=args.k))


if __name__ == "__main__":
    main()
