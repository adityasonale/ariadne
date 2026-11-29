from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
import pypdf
import os

class Ingestion:
    def __init__(self, data_dir):
        self.data_dir = data_dir

    def load_text_files(self):
        """
        Load all .txt files from the data directory.
        Returns a list of LangChain Document objects with source/page metadata.
        """
        all_documents = []
        txt_files = [f for f in os.listdir(self.data_dir) if f.endswith(".txt")]

        if not txt_files:
            raise ValueError(f"No .txt files found in dir: {self.data_dir}")

        for txt_file in txt_files:
            file_path = os.path.join(self.data_dir, txt_file)
            print(f"Loading {file_path}")
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            doc = Document(
                page_content=content,
                metadata={"source": txt_file, "page": 0}
            )
            all_documents.append(doc)
            print(f"Loaded {txt_file}")

        print(f"Total documents loaded: {len(all_documents)}")
        return all_documents

    def load_pdfs(self):
        """
        Load all PDFs from a directory.
        Returns a list of LangChain Document objects.
        Each Document has:
        - page_content : the raw text of that page
        - metadata     : { source, page }
        """
        all_documents = []

        pdf_files = [f for f in os.listdir(self.data_dir) if f.endswith(".pdf")]

        if not pdf_files:
            raise ValueError(f"No pdfs found in dir: {self.data_dir}")

        for pdf_file in pdf_files:
            file_path = os.path.join(self.data_dir, pdf_file)

            print(f"Loading {file_path}")

            loader = PyPDFLoader(file_path)
            documents = loader.load() # One document per page.

            print(f"Loaded {len(documents)} pages")
            all_documents.extend(documents)

        print(f"Total pages loaded: {len(all_documents)}")
        return all_documents

    def load_pdfs_without_langchain(self):
        """
        Load all PDFs from a directory without using LangChain.
        Returns a list of dictionaries, each representing a document page.
        Each dict has:
        - page_content : the raw text of that page
        - metadata     : { source, page }
        """
        all_documents = []

        pdf_files = [f for f in os.listdir(self.data_dir) if f.endswith(".pdf")]

        if not pdf_files:
            raise ValueError(f"No pdfs found in dir: {self.data_dir}")

        for pdf_file in pdf_files:
            file_path = os.path.join(self.data_dir, pdf_file)

            print(f"Loading {file_path}")

            with open(file_path, 'rb') as file:
                reader = pypdf.PdfReader(file)
                total_pages = len(reader.pages)
                for page_num in range(total_pages):
                    page = reader.pages[page_num]
                    text = page.extract_text()
                    document = {
                        'page_content': text,
                        'metadata': {
                            'source': file_path,
                            'page': page_num,
                            'file_name': os.path.basename(file_path),
                            'total_pages': total_pages
                        }
                    }
                    all_documents.append(document)

            print(f"Loaded {len(reader.pages)} pages")

        print(f"Total pages loaded: {len(all_documents)}")
        return all_documents