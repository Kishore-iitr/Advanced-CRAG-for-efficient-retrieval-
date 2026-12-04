"""
Standard / Naive RAG Pipeline.
Implements the baseline Retrieve-then-Read pattern without document evaluators,
without knowledge refinement, without web fallback, and without hallucination reflection.
"""

import time
from typing import Dict, Any, Optional
from langchain_core.messages import SystemMessage, HumanMessage
from src.llm_factory import get_llm
from src.vectorstore import get_retriever
from src.evaluators.hallucination_evaluator import get_hallucination_evaluator

NAIVE_RAG_SYSTEM_PROMPT = """You are a medical AI assistant. Answer the question using ONLY the provided reference documents.
If the reference documents do not contain the answer, do your best based on clinical knowledge."""


class NaiveRAGPipeline:
    """Standard RAG without corrective mechanisms."""

    def __init__(self, llm=None, retriever=None):
        self.llm = llm or get_llm()
        self.retriever = retriever or get_retriever()
        self.hallucination_evaluator = get_hallucination_evaluator()

    def run(self, query: str, ground_truth: Optional[str] = None) -> Dict[str, Any]:
        start_time = time.time()

        # 1. Retrieve top-k documents (blind retrieval)
        docs = self.retriever.retrieve(query, top_k=3)

        # 2. Concat raw context without filtering
        raw_context = "\n\n".join([f"Document [{d.metadata.get('id', 'N/A')}]: {d.page_content}" for d in docs])

        # 3. Generate response
        user_prompt = f"""Context:
{raw_context}

Question:
{query}

Answer:"""

        messages = [
            SystemMessage(content=NAIVE_RAG_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt)
        ]

        response = self.llm.invoke(messages)
        answer = response.content.strip()
        latency = round(time.time() - start_time, 3)

        # 4. Evaluate for hallucinations against context and ground truth
        eval_result = self.hallucination_evaluator.evaluate(
            query=query,
            context=raw_context,
            answer=answer,
            ground_truth=ground_truth
        )

        return {
            "query": query,
            "answer": answer,
            "pipeline": "naive_rag",
            "latency_seconds": latency,
            "retrieved_documents": [
                {
                    "id": d.metadata.get("id"),
                    "title": d.metadata.get("title"),
                    "score": d.metadata.get("retrieval_score", 0.0),
                    "content_preview": d.page_content[:150] + "..."
                }
                for d in docs
            ],
            "context_used": raw_context,
            "faithfulness_score": eval_result["faithfulness_score"],
            "hallucination_score": eval_result["hallucination_score"],
            "is_hallucinated": eval_result["is_hallucinated"],
            "eval_reasoning": eval_result["reasoning"],
            "unsupported_claims": eval_result["unsupported_claims"]
        }


# Singleton instance
naive_rag_instance = NaiveRAGPipeline()

def get_naive_rag_pipeline() -> NaiveRAGPipeline:
    return naive_rag_instance
