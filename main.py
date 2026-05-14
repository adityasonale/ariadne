import os
from src.ingestion  import Ingestion
from src.chunking   import Chunking
from src.indexing   import Indexing
from src.retrieval  import Retrieval
from src.generation import generate_answer
from src.model      import get_llm_service

DATA_DIR    = "./data"
CHROMA_DIR  = "./chroma_db"
COLLECTION  = "rag_pipeline"
MODEL_PATH  = "/models/Instruct/Qwen2.5-0.5B-Instruct"

def main():
    # Initialise LLM singleton before the query loop
    print("Loading LLM...")
    get_llm_service(MODEL_PATH)

    # Build or load index
    indexing = Indexing(CHROMA_DIR, COLLECTION)
    if os.path.exists(CHROMA_DIR) and os.listdir(CHROMA_DIR):
        print("Found existing index. Loading...")
        vector_store = indexing.load_index()
    else:
        print("No index found. Building from scratch...")
        documents    = Ingestion(DATA_DIR).load_text_files()
        chunks       = Chunking().chunk_documents(documents)
        vector_store = indexing.build_index(chunks)

    # Query loop
    print("\n" + "="*60)
    print("RAG Pipeline ready. Type 'quit' to exit.")
    print("="*60)

    retrieval = Retrieval()
    while True:
        question = input("\nYour question: ").strip()

        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue

        results = retrieval.retrieve(vector_store, question, k=4)
        answer  = generate_answer(results, question)

        print("\n" + "="*60)
        print("ANSWER:")
        print("="*60)
        print(answer)

if __name__ == "__main__":
    main()
