from ..crag.evaluator import RelevanceEvaluator

def get_confidence_score(query: str, chunk: str) -> dict:
    """
    Get the CRAG relevance score for a specific chunk against a query.
    
    Args:
        query: The question/query
        chunk: The text chunk to evaluate
    """
    try:
        evaluator = RelevanceEvaluator()
        result = evaluator.evaluate_chunk(query, chunk)
        
        return {
            "score": result.score,
            "state": result.state,
            "reason": result.reason
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}

