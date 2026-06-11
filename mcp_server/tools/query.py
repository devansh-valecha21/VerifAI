from ..crag.pipeline import CRAGPipeline

def ask_question(question: str) -> dict:
    """
    Ask a question against the indexed document using CRAG pipeline.
    
    Args:
        question: The question to ask
    """
    try:
        pipeline = CRAGPipeline()
        result = pipeline.run(question)
        
        return {
            "answer": result.answer,
            "confidence": result.confidence,
            "source": result.source,
            "chunks_retrieved": result.chunks_retrieved,
            "chunks_used": result.chunks_used
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}

