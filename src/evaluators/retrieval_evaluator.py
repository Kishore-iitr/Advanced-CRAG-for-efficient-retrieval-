"""
Retrieval Evaluator module for Corrective RAG (CRAG).
Assesses the relevance and confidence of each retrieved document.
Implements the canonical CRAG 3-way decision trigger: CORRECT, AMBIGUOUS, or INCORRECT.
"""

import json
import logging
from typing import List, Dict, Any, Tuple
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage
from src.config import settings
from src.llm_factory import get_llm

logger = logging.getLogger(__name__)

RETRIEVAL_GRADER_SYSTEM_PROMPT = """You are a rigorous clinical medical document evaluator.
Your mission is to evaluate whether a retrieved reference document contains factual, relevant information 
that directly helps answer the user's medical query.

You must respond ONLY with a valid JSON object formatted exactly as:
{
    "score": <float between 0.0 and 1.0 representing relevance confidence>,
    "grade": <"relevant" or "irrelevant">,
    "reasoning": "<concise explanation of why the document is or is not clinically relevant>"
}
Do not include any conversational preamble or markdown backticks around the JSON.
"""


class RetrievalEvaluator:
    """
    Evaluates retrieved documents against a query and determines whether retrieval is
    CORRECT (sufficient & accurate), INCORRECT (irrelevant/distractor), or AMBIGUOUS (partial).
    """

    def __init__(self, llm=None):
        self.llm = llm or get_llm(temperature=0.0)

    def grade_document(self, query: str, document: Document) -> Dict[str, Any]:
        """Grades an individual document for query relevance."""
        user_prompt = f"""Medical Query:
{query}

Retrieved Document:
{document.page_content}

Evaluate document relevance. Respond ONLY with JSON:"""

        messages = [
            SystemMessage(content=RETRIEVAL_GRADER_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]

        try:
            response = self.llm.invoke(messages)
            raw_content = response.content.strip()
            # Clean JSON markdown fences if present
            if raw_content.startswith("```"):
                raw_content = raw_content.split("```")[1]
                if raw_content.startswith("json"):
                    raw_content = raw_content[4:]
            data = json.loads(raw_content.strip())
            score = float(data.get("score", 0.0))
            grade = data.get("grade", "irrelevant")
            reasoning = data.get("reasoning", "")
            return {
                "score": score,
                "grade": grade,
                "reasoning": reasoning,
                "document": document
            }
        except Exception as e:
            logger.warning(f"Error parsing retrieval grade: {e}. Using heuristic scoring.")
            # Fallback heuristic using document's internal retrieval score
            ret_score = document.metadata.get("retrieval_score", 0.5)
            grade = "relevant" if ret_score >= 0.5 else "irrelevant"
            return {
                "score": ret_score,
                "grade": grade,
                "reasoning": "Heuristic fallback evaluation",
                "document": document
            }

    def evaluate_retrieval(self, query: str, documents: List[Document]) -> Dict[str, Any]:
        """
        Evaluates a batch of retrieved documents and determines the CRAG action:
        - CORRECT: Mean score >= threshold_correct
        - INCORRECT: Max score < threshold_incorrect (or no documents)
        - AMBIGUOUS: Borderline confidence requiring both internal refinement and web search
        """
        if not documents:
            return {
                "action": "INCORRECT",
                "confidence": 0.0,
                "graded_docs": [],
                "relevant_docs": [],
                "reasoning": "No documents were retrieved from the local knowledge base."
            }

        graded_docs = [self.grade_document(query, doc) for doc in documents]
        scores = [g["score"] for g in graded_docs]
        max_score = max(scores) if scores else 0.0
        avg_score = sum(scores) / len(scores) if scores else 0.0

        relevant_docs = [g["document"] for g in graded_docs if g["grade"] == "relevant" or g["score"] >= 0.5]

        # Determine CRAG Action
        if max_score >= settings.threshold_correct and len(relevant_docs) >= 1:
            action = "CORRECT"
            reasoning = f"High confidence retrieval (max score: {max_score:.2f}). Local knowledge is reliable."
        elif max_score < settings.threshold_incorrect or len(relevant_docs) == 0:
            action = "INCORRECT"
            reasoning = f"Low confidence retrieval (max score: {max_score:.2f}). Local knowledge is irrelevant or missing; triggering web search."
        else:
            action = "AMBIGUOUS"
            reasoning = f"Ambiguous retrieval confidence (avg score: {avg_score:.2f}, max: {max_score:.2f}). Knowledge refinement and supplementary web search required."

        return {
            "action": action,
            "confidence": round(max_score, 3),
            "avg_score": round(avg_score, 3),
            "graded_docs": graded_docs,
            "relevant_docs": relevant_docs,
            "reasoning": reasoning
        }
