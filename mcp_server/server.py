import mcp
from mcp.server.fastmcp import FastMCP
from dotenv import load_dotenv

# Load env variables
load_dotenv()

from mcp_server.tools.upload import upload_document as _upload_document
from mcp_server.tools.query import ask_question as _ask_question
from mcp_server.tools.clear import clear_knowledge_base as _clear_knowledge_base
from mcp_server.tools.confidence import get_confidence_score as _get_confidence_score

# Initialize the MCP Server
server = FastMCP("crag-qa-server")

@server.tool()
def upload_document(file_path: str) -> dict:
    """
    Upload and index a PDF document into the CRAG knowledge base.
    
    Args:
        file_path: absolute path to the PDF file
    """
    return _upload_document(file_path)

@server.tool()
def ask_question(question: str) -> dict:
    """
    Ask a question against the indexed document using CRAG pipeline.
    
    Args:
        question: The question to ask
    """
    return _ask_question(question)

@server.tool()
def clear_knowledge_base() -> dict:
    """
    Clear all indexed documents from the knowledge base.
    """
    return _clear_knowledge_base()

@server.tool()
def get_confidence_score(query: str, chunk: str) -> dict:
    """
    Get the CRAG relevance score for a specific chunk against a query.
    
    Args:
        query: The query string to evaluate against
        chunk: The text chunk to evaluate
    """
    return _get_confidence_score(query, chunk)

if __name__ == "__main__":
    import sys
    transport = sys.argv[1] if len(sys.argv) > 1 else "stdio"
    
    if transport == "sse":
        server.run(transport="sse")
    else:
        server.run(transport="stdio")