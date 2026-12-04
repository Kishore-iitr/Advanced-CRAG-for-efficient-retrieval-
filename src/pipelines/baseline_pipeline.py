"""
Baseline Standalone LLM Pipeline (No Retrieval / No RAG).
Used as a benchmark baseline to demonstrate how standalone LLMs suffer from hallucinations
due to outdated parametric memory, lack of grounding, or trick medical queries.
"""

import time
from typing import Dict, Any, Optional
from langchain_core.messages import SystemMessage, HumanMessage
from src.llm_factory import get_llm
from src.evaluators.hallucination_evaluator import get_hallucination_evaluator

BASELINE_SYSTEM_PROMPT = """You are a medical AI assistant. Answer the following clinical medical question 
based on your knowledge. Provide a direct, actionable answer."""


class BaselinePipeline:
    """Executes queries directly against the LLM without external document retrieval."""

    def __init__(self, llm=None):
        self.llm = llm or get_llm()
        self.hallucination_evaluator = get_hallucination_evaluator()

    def run(self, query: str, ground_truth: Optional[str] = None) -> Dict[str, Any]:
        start_time = time.time()
        messages = [
            SystemMessage(content=BASELINE_SYSTEM_PROMPT),
            HumanMessage(content=query)
        ]

        response = self.llm.invoke(messages)
        answer = response.content.strip()
        latency = round(time.time() - start_time, 3)

        # Evaluate against ground truth (since baseline has no context)
        eval_result = self.hallucination_evaluator.evaluate(
            query=query,
            context=ground_truth or "",
            answer=answer,
            ground_truth=ground_truth
        )

        return {
            "query": query,
            "answer": answer,
            "pipeline": "standalone_llm",
            "latency_seconds": latency,
            "retrieved_documents": [],
            "faithfulness_score": eval_result["faithfulness_score"],
            "hallucination_score": eval_result["hallucination_score"],
            "is_hallucinated": eval_result["is_hallucinated"],
            "eval_reasoning": eval_result["reasoning"],
            "unsupported_claims": eval_result["unsupported_claims"]
        }


# Singleton instance
baseline_pipeline_instance = BaselinePipeline()

def get_baseline_pipeline() -> BaselinePipeline:
    return baseline_pipeline_instance
