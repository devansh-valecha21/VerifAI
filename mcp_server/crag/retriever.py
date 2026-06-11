import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Load environment variables
load_dotenv()

class PDFRetriever:
    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(PDFRetriever, cls).__new__(cls, *args, **kwargs)
            cls._instance._init_once()
        return cls._instance

    def _init_once(self):
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        self.vectorstore = None
        self.chunk_count = 0

    def load_and_index(self, pdf_path: str):
        """Parse PDF, chunk, embed, and store in FAISS index in memory."""
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        chunks = self.text_splitter.split_documents(documents)
        
        if self.vectorstore is None:
            self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        else:
            self.vectorstore.add_documents(chunks)
            
        self.chunk_count += len(chunks)

    def retrieve(self, query: str, k: int = 4):
        """Return top-k chunks with scores."""
        if self.vectorstore is None:
            return []
        
        # Returns list of (Document, float) where float is distance/score
        results = self.vectorstore.similarity_search_with_score(query, k=k)
        return results

    def clear(self):
        """Wipe the FAISS index."""
        self.vectorstore = None
        self.chunk_count = 0

    def get_chunk_count(self):
        """Return number of indexed chunks."""
        return self.chunk_count

