# VerifAI 🔍

> An MCP server that answers questions from your documents using **CRAG (Corrective RAG)** — automatically detecting when retrieved context is unreliable and falling back to web search to eliminate hallucinations.

---

## What is VerifAI?

Most RAG systems blindly pass retrieved chunks to the LLM, even when those chunks are irrelevant. **VerifAI fixes this** by evaluating retrieval quality before generating any answer.

Every query goes through a 3-state confidence pipeline:

| State | Score | Action |
|---|---|---|
| ✅ CORRECT | > 7 | Use document chunks directly |
| ⚠️ AMBIGUOUS | 4–7 | Combine document + web search |
| ❌ INCORRECT | < 4 | Discard chunks, use web search only |

---

## Architecture

```
User Query
    │
    ▼
FAISS Vector Store ──► Retrieve top-4 chunks
    │
    ▼
LLM Evaluator (Groq) ──► Score each chunk (0–10)
    │
    ├── CORRECT  ──────────────────────► Generate Answer
    ├── AMBIGUOUS ──► Tavily Web Search ► Merge ► Generate Answer  
    └── INCORRECT ──► Tavily Web Search ──────► Generate Answer
```

---

## Tech Stack

| Layer | Tool |
|---|---|
| MCP Server | `mcp` Python SDK |
| LLM | Groq (`llama3-70b-8192`) |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| Vector Store | FAISS |
| Web Fallback | Tavily Search API |
| PDF Parsing | LangChain + PyPDF |

---

## MCP Tools

### `upload_document`
Upload and index a PDF into the knowledge base.
```json
{ "file_path": "/absolute/path/to/document.pdf" }
```
Returns: `{ "status": "success", "chunks_indexed": 42 }`

### `ask_question`
Ask a question using the full CRAG pipeline.
```json
{ "question": "What is multi-head attention?" }
```
Returns:
```json
{
  "answer": "Multi-head attention allows...",
  "confidence": "CORRECT",
  "source": "vector_db",
  "chunks_retrieved": 4,
  "chunks_used": 3
}
```

### `get_confidence_score`
Evaluate relevance of a specific chunk against a query.
```json
{ "query": "What is attention?", "chunk": "Attention is a mechanism..." }
```
Returns: `{ "score": 8.5, "state": "CORRECT", "reason": "Chunk directly addresses the query" }`

### `clear_knowledge_base`
Wipe all indexed documents.
```json
{}
```
Returns: `{ "status": "success", "message": "Knowledge base cleared" }`

---

## Setup

### 1. Clone & create virtual environment
```bash
git clone https://github.com/yourusername/VerifAI.git
cd VerifAI/crag-mcp
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure environment
```bash
cp .env.example .env
```
Fill in your `.env`:
```
GROQ_API_KEY=your_groq_key       # https://console.groq.com (free)
TAVILY_API_KEY=your_tavily_key   # https://app.tavily.com (free tier)
```

### 4. Run the server
```bash
# For MCP Inspector (SSE)
python -m mcp_server.server sse

# For Claude Desktop (stdio)
python -m mcp_server.server stdio
```

### 5. Test with MCP Inspector
```bash
npx @modelcontextprotocol/inspector
```
Connect to: `http://localhost:8000/sse`

---

## Claude Desktop Config

Add to `claude_desktop_config.json`:
```json
{
  "mcpServers": {
    "crag-qa-server": {
      "command": "python",
      "args": ["-m", "mcp_server.server", "stdio"],
      "cwd": "/absolute/path/to/crag-mcp"
    }
  }
}
```

---

## Why CRAG over RAG?

| Problem with plain RAG | How VerifAI fixes it |
|---|---|
| Irrelevant chunks passed to LLM | Evaluator scores every chunk before use |
| Hallucinations from poor retrieval | INCORRECT state triggers full web search |
| No signal on answer reliability | Every response includes confidence state |
| Static knowledge cutoff | Tavily fallback fetches live web results |

---

## Project Structure

```
crag-mcp/
├── mcp_server/
│   ├── server.py              # MCP server entry point
│   ├── tools/
│   │   ├── upload.py          # upload_document tool
│   │   ├── query.py           # ask_question tool
│   │   ├── clear.py           # clear_knowledge_base tool
│   │   └── confidence.py      # get_confidence_score tool
│   └── crag/
│       ├── pipeline.py        # Full CRAG orchestration
│       ├── evaluator.py       # LLM-based relevance scorer
│       └── retriever.py       # FAISS + PDF ingestion
├── requirements.txt
├── .env.example
└── README.md
```

---

## License

MIT