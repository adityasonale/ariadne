
class Retrieval:
    def retrieve(self, vector_store, query, k=3):
        results = vector_store.similarity_search_with_score(query, k)

        print(f"\nTop {k} retrieved chunks for: '{query}'")
        print("-" * 60)

        for i, (doc, score) in enumerate(results):
            print(f"\nChunk {i+1} | Score: {score:.4f} | "
                f"Source: {doc.metadata.get('source', 'unknown')} | "
                f"Page: {doc.metadata.get('page', '?')}")
            print(doc.page_content[:200] + "...")

        return results