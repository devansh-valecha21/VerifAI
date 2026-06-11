import os
from ..crag.retriever import PDFRetriever

def upload_document(file_path: str) -> dict:
    """
    Upload and index a PDF document into the CRAG knowledge base.
    
    Args:
        file_path: absolute path to the PDF file
    """
    try:
        if not os.path.exists(file_path):
            return {"status": "error", "message": f"File does not exist: {file_path}"}
        if not file_path.lower().endswith('.pdf'):
            return {"status": "error", "message": "File must be a .pdf document"}
            
        retriever = PDFRetriever()
        retriever.load_and_index(file_path)
        
        return {
            "status": "success",
            "file": os.path.basename(file_path),
            "chunks_indexed": retriever.get_chunk_count()
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}

