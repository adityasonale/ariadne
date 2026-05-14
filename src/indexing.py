from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

EMBD_MODEL_PATH = "/Users/adityasonale/Batcave/models/embedding/all-MiniLM-L6-v2"

class Indexing:
    def __init__(self, chroma_dir, collection_name):
        self.chroma_dir = chroma_dir
        self.collection_name = collection_name

    def build_index(self, chunks):
        """
        Embed each chunk and store in a persistent Chroma vector store.
        """
        print("Initializing embedding model")
        embeddings = HuggingFaceEmbeddings(model_name=EMBD_MODEL_PATH)

        print(f"Embedding {len(chunks)} chunks and storing in Chroma...")
        print("This may take a few minutes...")

        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=self.collection_name,
            persist_directory=self.chroma_dir,
        )

        print(f"Index built. {vector_store._collection.count()} vectors stored.")
        return vector_store

    def load_index(self):
        """
        Load an existing Chroma index from disk.
        Use this on subsequent runs — avoids re-embedding.
        """
        embeddings = HuggingFaceEmbeddings(model_name=EMBD_MODEL_PATH)

        vector_store = Chroma(
            collection_name=self.collection_name,
            embedding_function=embeddings,
            persist_directory=self.chroma_dir,
        )

        count = vector_store._collection.count()
        if count == 0:
            raise ValueError("Index is empty. Run build_index() first.")

        print(f"Loaded existing index with {count} vectors.")
        return vector_store
