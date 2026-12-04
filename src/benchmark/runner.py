"""
Benchmark Runner module.
Executes systematic comparative evaluations across:
1. Standalone LLM Baseline
2. Standard / Naive RAG
3. Advanced Corrective RAG (LangGraph CRAG)

Computes hallucination scores, faithfulness, factual accuracy, and relative hallucination reduction.
"""

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional

from src.config import settings
from src.pipelines.baseline_pipeline import get_baseline_pipeline
from src.pipelines.naive_rag_pipeline import get_naive_rag_pipeline
from src.pipelines.crag_graph import get_crag_graph
from src.benchmark.metrics import compute_key_fact_recall, aggregate_pipeline_metrics, compute_relative_reduction

logger = logging.getLogger(__name__)


class BenchmarkRunner:
    """Executes evaluation benchmarks and generates comparative analytics."""

    def __init__(self, qa_dataset_path: Path = settings.qa_dataset_path):
        self.qa_dataset_path = qa_dataset_path
        self.baseline_pipeline = get_baseline_pipeline()
        self.naive_rag = get_naive_rag_pipeline()
        self.crag_pipeline = get_crag_graph()

    def load_dataset(self) -> List[Dict[str, Any]]:
        if not self.qa_dataset_path.exists():
            raise FileNotFoundError(f"QA Dataset not found at {self.qa_dataset_path}")
        with open(self.qa_dataset_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def run_benchmark(self, sample_limit: Optional[int] = None) -> Dict[str, Any]:
        """
        Runs the full benchmark suite across all questions for all 3 pipelines.
        """
        dataset = self.load_dataset()
        if sample_limit and sample_limit > 0:
            dataset = dataset[:sample_limit]

        logger.info(f"Starting Medical Benchmark over {len(dataset)} evaluation questions...")
        start_time = time.time()

        baseline_results = []
        naive_results = []
        crag_results = []

        for idx, item in enumerate(dataset):
            q_id = item["id"]
            question = item["question"]
            ground_truth = item["ground_truth"]
            key_facts = item.get("key_facts", [])
            category = item.get("category", "clinical")

            logger.info(f"[{idx+1}/{len(dataset)}] Evaluating question: {q_id} ({category})")

            # 1. Standalone Baseline
            base_res = self.baseline_pipeline.run(query=question, ground_truth=ground_truth)
            base_fact_recall = compute_key_fact_recall(base_res["answer"], key_facts)
            baseline_results.append({
                "id": q_id,
                "category": category,
                "question": question,
                "ground_truth": ground_truth,
                "answer": base_res["answer"],
                "faithfulness_score": base_res["faithfulness_score"],
                "hallucination_score": base_res["hallucination_score"],
                "is_hallucinated": base_res["is_hallucinated"],
                "key_fact_recall": base_fact_recall,
                "latency_seconds": base_res["latency_seconds"],
                "reasoning": base_res.get("eval_reasoning", ""),
            })

            # 2. Naive RAG
            naive_res = self.naive_rag.run(query=question, ground_truth=ground_truth)
            naive_fact_recall = compute_key_fact_recall(naive_res["answer"], key_facts)
            naive_results.append({
                "id": q_id,
                "category": category,
                "question": question,
                "ground_truth": ground_truth,
                "answer": naive_res["answer"],
                "retrieved_docs_count": len(naive_res.get("retrieved_documents", [])),
                "faithfulness_score": naive_res["faithfulness_score"],
                "hallucination_score": naive_res["hallucination_score"],
                "is_hallucinated": naive_res["is_hallucinated"],
                "key_fact_recall": naive_fact_recall,
                "latency_seconds": naive_res["latency_seconds"],
                "reasoning": naive_res.get("eval_reasoning", ""),
            })

            # 3. Advanced CRAG
            crag_res = self.crag_pipeline.run(query=question, ground_truth=ground_truth)
            crag_fact_recall = compute_key_fact_recall(crag_res["answer"], key_facts)
            crag_results.append({
                "id": q_id,
                "category": category,
                "question": question,
                "ground_truth": ground_truth,
                "answer": crag_res["answer"],
                "retrieval_action": crag_res.get("retrieval_action"),
                "retrieval_confidence": crag_res.get("retrieval_confidence"),
                "web_search_used": crag_res.get("web_search_used"),
                "faithfulness_score": crag_res["faithfulness_score"],
                "hallucination_score": crag_res["hallucination_score"],
                "is_hallucinated": crag_res["is_hallucinated"],
                "key_fact_recall": crag_fact_recall,
                "latency_seconds": crag_res["latency_seconds"],
                "reasoning": crag_res.get("hallucination_reasoning", ""),
                "trace": crag_res.get("trace", []),
            })

        # Aggregated Metrics
        baseline_summary = aggregate_pipeline_metrics(baseline_results)
        naive_summary = aggregate_pipeline_metrics(naive_results)
        crag_summary = aggregate_pipeline_metrics(crag_results)

        # Compute Hallucination Reductions
        reduction_vs_baseline = compute_relative_reduction(
            baseline_summary["hallucination_rate_percent"],
            crag_summary["hallucination_rate_percent"]
        )
        reduction_vs_naive = compute_relative_reduction(
            naive_summary["hallucination_rate_percent"],
            crag_summary["hallucination_rate_percent"]
        )

        total_benchmark_time = round(time.time() - start_time, 2)

        benchmark_data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "total_runtime_seconds": total_benchmark_time,
            "sample_count": len(dataset),
            "executive_summary": {
                "crag_hallucination_reduction_vs_baseline_pct": reduction_vs_baseline,
                "crag_hallucination_reduction_vs_naive_pct": reduction_vs_naive,
                "baseline_hallucination_rate_pct": baseline_summary["hallucination_rate_percent"],
                "naive_rag_hallucination_rate_pct": naive_summary["hallucination_rate_percent"],
                "crag_hallucination_rate_pct": crag_summary["hallucination_rate_percent"],
                "crag_faithfulness_score": crag_summary["mean_faithfulness_score"],
                "naive_rag_faithfulness_score": naive_summary["mean_faithfulness_score"],
                "baseline_faithfulness_score": baseline_summary["mean_faithfulness_score"],
            },
            "pipeline_summaries": {
                "standalone_llm": baseline_summary,
                "naive_rag": naive_summary,
                "advanced_crag": crag_summary,
            },
            "detailed_question_results": {
                "standalone_llm": baseline_results,
                "naive_rag": naive_results,
                "advanced_crag": crag_results,
            }
        }

        # Cache results to disk
        with open(settings.benchmark_cache_path, "w", encoding="utf-8") as f:
            json.dump(benchmark_data, f, indent=2)

        logger.info(f"Benchmark complete! Saved results to {settings.benchmark_cache_path}")
        return benchmark_data


# Singleton instance
benchmark_runner_instance = BenchmarkRunner()

def get_benchmark_runner() -> BenchmarkRunner:
    return benchmark_runner_instance


if __name__ == "__main__":
    runner = get_benchmark_runner()
    print("Running Medical CRAG Benchmark Suite...")
    report = runner.run_benchmark()
    print("\n--- BENCHMARK RESULTS ---")
    print(f"Standalone LLM Hallucination Rate: {report['executive_summary']['baseline_hallucination_rate_pct']}%")
    print(f"Naive RAG Hallucination Rate:      {report['executive_summary']['naive_rag_hallucination_rate_pct']}%")
    print(f"Advanced CRAG Hallucination Rate:  {report['executive_summary']['crag_hallucination_rate_pct']}%")
    print(f"\nCRAG Hallucination Reduction vs Baseline: {report['executive_summary']['crag_hallucination_reduction_vs_baseline_pct']}%")
    print(f"CRAG Hallucination Reduction vs Naive RAG: {report['executive_summary']['crag_hallucination_reduction_vs_naive_pct']}%")
