from langchain_text_splitters import RecursiveCharacterTextSplitter

class Chunking:
    def __init__(self, chunk_size=500, chunk_overlap=50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_documents(self, documents):
        """
        Split documents into smaller chunks for retrieval.
        
        chunk_size    : max characters per chunk (~125 words)
        chunk_overlap : characters shared between adjacent chunks
                        prevents losing context at boundaries
        """

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""],
            length_function=len,
        )

        chunks = splitter.split_documents(documents)

        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i
            chunk.metadata["chunk_length"] = len(chunk.page_content)

        print(f"Created {len(chunks)} chunks from {len(documents)} pages")
        print(f"Avg chunk size: {sum(len(c.page_content) for c in chunks) // len(chunks)} chars")
        return chunks
