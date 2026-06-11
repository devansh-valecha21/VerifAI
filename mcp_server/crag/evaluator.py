import json
import re
from dataclasses import dataclass
from typing import Dict, Any
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

@dataclass
class EvaluatorResult:
    score: float
    state: str
    reason: str

class RelevanceEvaluator:
    def __init__(self):
        self.llm = ChatGroq(
            model="llama3-70b-8192",
            temperature=0.0
        )
        self.system_prompt = """You are a strict JSON relevance evaluator.
Your task is to score how relevant the provided text chunk is to the given query on a scale from 0 to 10.
You must respond with ONLY a valid JSON object in the following format:
{"score": float, "reason": "string"}
Do not include any markdown formatting like ```json, do not include any preamble, and do not include explanations outside the JSON."""

    def _score_text(self, query: str, text: str) -> Dict[str, Any]:
        prompt = f"Query: {query}\n\nText: {text}\n\nScore the relevance from 0 to 10. Output JSON only."
        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=prompt)
        ]
        
        try:
            response = self.llm.invoke(messages)
            content = response.content.strip()
            
            # Defensive cleaning in case the LLM disobeys instructions
            if content.startswith("```json"):
                content = content[7:-3].strip()
            elif content.startswith("```"):
                content = content[3:-3].strip()
                
            data = json.loads(content)
            return data
        except Exception as e:
            # Default to AMBIGUOUS (score 5.0) on parse failure
            return {"score": 5.0, "reason": f"Parsing failed: {str(e)}"}

    def evaluate_chunk(self, query: str, chunk: str) -> EvaluatorResult:
        result = self._score_text(query, chunk)
        
        try:
            score = float(result.get("score", 5.0))
        except ValueError:
            score = 5.0
            
        reason = str(result.get("reason", "Parse failure default reason"))
        
        if score >= 7.0:
            state = "CORRECT"
        elif score >= 4.0:
            state = "AMBIGUOUS"
        else:
            state = "INCORRECT"
            
        return EvaluatorResult(score=score, state=state, reason=reason)

    def decompose_and_recompose(self, query: str, chunk: str) -> str:
        # Simple sentence splitting by punctuation followed by whitespace
        sentences = re.split(r'(?<=[.!?])\s+', chunk.strip())
        sentences = [s.strip() for s in sentences if s.strip()]
        
        kept_sentences = []
        for sentence in sentences:
            result = self._score_text(query, sentence)
            try:
                score = float(result.get("score", 5.0))
            except ValueError:
                score = 5.0
                
            if score >= 5.0:
                kept_sentences.append(sentence)
                
        return " ".join(kept_sentences)

