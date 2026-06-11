from ..crag.retriever import PDFRetriever

def clear_knowledge_base() -> dict:
    """
    Clear all indexed documents from the knowledge base.
    """
    try:
        retriever = PDFRetriever()
        retriever.clear()
        return {"status": "success", "message": "Knowledge base cleared"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

