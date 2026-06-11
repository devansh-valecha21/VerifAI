from dataclasses import dataclass
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_community.tools.tavily_search import TavilySearchResults

from .retriever import PDFRetriever
from .evaluator import RelevanceEvaluator

load_dotenv()

@dataclass
class CRAGResult:
    answer: str
    confidence: str
    source: str
    chunks_retrieved: int
    chunks_used: int

class CRAGPipeline:
    def __init__(self):
        self.retriever = PDFRetriever()
        self.evaluator = RelevanceEvaluator()
        self.llm = ChatGroq(model="llama3-70b-8192", temperature=0.0)
        self.tavily_tool = TavilySearchResults(max_results=3)

    def run(self, query: str) -> CRAGResult:
        if self.retriever.vectorstore is None:
            raise ValueError("No document indexed. Use upload_document tool first.")

        # 1. Retrieve top-4 chunks
        retrieved_docs = self.retriever.retrieve(query, k=4)
        chunks_retrieved = len(retrieved_docs)
        
        # 2. Evaluate each chunk
        eval_results = []
        for doc, score in retrieved_docs:
            chunk = doc.page_content
            eval_res = self.evaluator.evaluate_chunk(query, chunk)
            eval_results.append((chunk, eval_res))

        states = [res.state for _, res in eval_results]
        
        if not states:
            all_incorrect = True
            has_ambiguous = False
        else:
            all_incorrect = all(s == "INCORRECT" for s in states)
            has_ambiguous = any(s == "AMBIGUOUS" for s in states)

        context_parts = []
        chunks_used = 0

        # 3. Decision logic
        if all_incorrect:
            source = "web_search"
            confidence = "INCORRECT"
            web_results = self.tavily_tool.invoke({"query": query})
            if isinstance(web_results, list):
                context_parts.extend([d.get("content", "") for d in web_results])
                
        elif has_ambiguous:
            source = "both"
            confidence = "AMBIGUOUS"
            for chunk, res in eval_results:
                if res.state == "CORRECT":
                    context_parts.append(chunk)
                    chunks_used += 1
                elif res.state == "AMBIGUOUS":
                    filtered = self.evaluator.decompose_and_recompose(query, chunk)
                    if filtered:
                        context_parts.append(filtered)
                        chunks_used += 1
                        
            web_results = self.tavily_tool.invoke({"query": query})
            if isinstance(web_results, list):
                context_parts.extend([d.get("content", "") for d in web_results])
                
        else:
            # All CORRECT or mixed CORRECT/INCORRECT without AMBIGUOUS
            source = "vector_db"
            confidence = "CORRECT"
            for chunk, res in eval_results:
                if res.state == "CORRECT":
                    context_parts.append(chunk)
                    chunks_used += 1

        # 4. Build final context string
        context = "\n\n".join(context_parts)

        # 5. Generate final answer
        messages = [
            SystemMessage(content="Answer only from the provided context.\nIf the context is insufficient, say so clearly.\nDo not hallucinate."),
            HumanMessage(content=f"Context: {context}\n\nQuestion: {query}")
        ]
        
        response = self.llm.invoke(messages)
        answer = response.content.strip()

        # 6. Return CRAGResult
        return CRAGResult(
            answer=answer,
            confidence=confidence,
            source=source,
            chunks_retrieved=chunks_retrieved,
            chunks_used=chunks_used
        )

