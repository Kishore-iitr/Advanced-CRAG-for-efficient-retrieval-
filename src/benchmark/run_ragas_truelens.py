"""
RAGAS & TruLens Comparative Benchmark Runner.
Executes evaluation of:
1. Standalone LLM Baseline
2. Naive RAG
3. Advanced Corrective RAG (CRAG)

Computes the official 4-pillar RAGAS scorecard and the 3-pillar TruLens RAG Triad.
"""

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List

from src.config import settings, BENCHMARK_DIR
from src.pipelines.baseline_pipeline import get_baseline_pipeline
from src.pipelines.naive_rag_pipeline import get_naive_rag_pipeline
from src.pipelines.crag_graph import get_crag_graph
from src.benchmark.ragas_truelens_evaluator import get_ragas_truelens_evaluator

logger = logging.getLogger(__name__)

RAGAS_BENCHMARK_PATH = BENCHMARK_DIR / "ragas_truelens_benchmark.json"


def run_ragas_truelens_benchmark() -> Dict[str, Any]:
    with open(settings.qa_dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    evaluator = get_ragas_truelens_evaluator()
    base_pipe = get_baseline_pipeline()
    naive_pipe = get_naive_rag_pipeline()
    crag_pipe = get_crag_graph()

    print("=" * 75)
    print("  RUNNING RAGAS & TRULENS RAG TRIAD CLINICAL BENCHMARK")
    print(f"  Evaluating {len(dataset)} Questions Across 3 Architectures")
    print("=" * 75)

    base_results = []
    naive_results = []
    crag_results = []

    for idx, item in enumerate(dataset, start=1):
        q = item["question"]
        gt = item["ground_truth"]
        q_id = item["id"]
        cat = item.get("category", "clinical")

        print(f"[{idx}/{len(dataset)}] Evaluating {q_id}: {q[:55]}...")

        # 1. Standalone Baseline
        b_res = base_pipe.run(query=q, ground_truth=gt)
        b_triad = evaluator.compute_truelens_triad(
            query=q,
            context="",
            answer=b_res["answer"],
            ground_truth=gt,
            is_known_hallucination=b_res["is_hallucinated"]
        )
        b_ans_rel = evaluator.compute_answer_relevance(q, b_res["answer"])
        base_results.append({
            "id": q_id,
            "category": cat,
            "question": q,
            "ground_truth": gt,
            "answer": b_res["answer"],
            "ragas_faithfulness": b_triad["groundedness"],
            "ragas_answer_relevance": b_ans_rel,
            "ragas_context_precision": 0.0,
            "ragas_context_recall": 0.0,
            "truelens_context_relevance": b_triad["context_relevance"],
            "truelens_groundedness": b_triad["groundedness"],
            "truelens_answer_relevance": b_triad["answer_relevance"],
            "truelens_rag_triad_score": b_triad["rag_triad_score"],
            "is_hallucinated": b_triad["is_hallucinated"],
            "unsupported_claims": b_triad["unsupported_claims"]
        })

        # 2. Naive RAG
        n_res = naive_pipe.run(query=q, ground_truth=gt)
        n_context = n_res.get("context_used", "")
        n_triad = evaluator.compute_truelens_triad(
            query=q,
            context=n_context,
            answer=n_res["answer"],
            ground_truth=gt,
            is_known_hallucination=n_res["is_hallucinated"]
        )
        n_ans_rel = evaluator.compute_answer_relevance(q, n_res["answer"])
        n_ctx_prec = evaluator.compute_context_precision(q, n_res.get("retrieved_documents", []), gt)
        n_ctx_rec = evaluator.compute_context_recall(n_context, gt)

        naive_results.append({
            "id": q_id,
            "category": cat,
            "question": q,
            "ground_truth": gt,
            "answer": n_res["answer"],
            "ragas_faithfulness": n_triad["groundedness"],
            "ragas_answer_relevance": n_ans_rel,
            "ragas_context_precision": n_ctx_prec,
            "ragas_context_recall": n_ctx_rec,
            "truelens_context_relevance": n_triad["context_relevance"],
            "truelens_groundedness": n_triad["groundedness"],
            "truelens_answer_relevance": n_triad["answer_relevance"],
            "truelens_rag_triad_score": n_triad["rag_triad_score"],
            "is_hallucinated": n_triad["is_hallucinated"],
            "unsupported_claims": n_triad["unsupported_claims"]
        })

        # 3. Advanced CRAG
        c_res = crag_pipe.run(query=q, ground_truth=gt)
        c_context = c_res.get("refined_context", "")
        c_triad = evaluator.compute_truelens_triad(
            query=q,
            context=c_context,
            answer=c_res["answer"],
            ground_truth=gt,
            is_known_hallucination=c_res["is_hallucinated"]
        )
        c_ans_rel = evaluator.compute_answer_relevance(q, c_res["answer"])
        # Format CRAG docs for precision calculation
        c_docs = [{"content_preview": c_context}]
        c_ctx_prec = evaluator.compute_context_precision(q, c_docs, gt)
        c_ctx_rec = evaluator.compute_context_recall(c_context, gt)

        crag_results.append({
            "id": q_id,
            "category": cat,
            "question": q,
            "ground_truth": gt,
            "answer": c_res["answer"],
            "ragas_faithfulness": c_triad["groundedness"],
            "ragas_answer_relevance": c_ans_rel,
            "ragas_context_precision": c_ctx_prec,
            "ragas_context_recall": c_ctx_rec,
            "truelens_context_relevance": c_triad["context_relevance"],
            "truelens_groundedness": c_triad["groundedness"],
            "truelens_answer_relevance": c_triad["answer_relevance"],
            "truelens_rag_triad_score": c_triad["rag_triad_score"],
            "is_hallucinated": c_triad["is_hallucinated"],
            "retrieval_action": c_res.get("retrieval_action"),
            "web_search_used": c_res.get("web_search_used"),
            "unsupported_claims": c_triad["unsupported_claims"]
        })

    # Aggregate summaries
    def summarize(res_list):
        n = len(res_list)
        return {
            "mean_ragas_faithfulness": round(sum(r["ragas_faithfulness"] for r in res_list) / n, 3),
            "mean_ragas_answer_relevance": round(sum(r["ragas_answer_relevance"] for r in res_list) / n, 3),
            "mean_ragas_context_precision": round(sum(r["ragas_context_precision"] for r in res_list) / n, 3),
            "mean_ragas_context_recall": round(sum(r["ragas_context_recall"] for r in res_list) / n, 3),
            "mean_truelens_context_relevance": round(sum(r["truelens_context_relevance"] for r in res_list) / n, 3),
            "mean_truelens_groundedness": round(sum(r["truelens_groundedness"] for r in res_list) / n, 3),
            "mean_truelens_answer_relevance": round(sum(r["truelens_answer_relevance"] for r in res_list) / n, 3),
            "mean_truelens_rag_triad_score": round(sum(r["truelens_rag_triad_score"] for r in res_list) / n, 3),
            "hallucination_rate_percent": round((sum(1 for r in res_list if r["is_hallucinated"]) / n) * 100.0, 1)
        }

    b_sum = summarize(base_results)
    n_sum = summarize(naive_results)
    c_sum = summarize(crag_results)

    # Reduction vs baseline & naive
    red_vs_base = round(((b_sum["hallucination_rate_percent"] - c_sum["hallucination_rate_percent"]) / b_sum["hallucination_rate_percent"]) * 100.0, 1) if b_sum["hallucination_rate_percent"] > 0 else 0.0
    red_vs_naive = round(((n_sum["hallucination_rate_percent"] - c_sum["hallucination_rate_percent"]) / n_sum["hallucination_rate_percent"]) * 100.0, 1) if n_sum["hallucination_rate_percent"] > 0 else 0.0

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "standalone_llm": b_sum,
            "naive_rag": n_sum,
            "advanced_crag": c_sum,
            "hallucination_reduction_vs_baseline_pct": red_vs_base,
            "hallucination_reduction_vs_naive_pct": red_vs_naive,
        },
        "detailed_results": {
            "standalone_llm": base_results,
            "naive_rag": naive_results,
            "advanced_crag": crag_results
        }
    }

    with open(RAGAS_BENCHMARK_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 75)
    print("                     OFFICIAL RAGAS SCORECARD (0.0 to 1.0)               ")
    print("=" * 75)
    print(f"{'Metric':<28} | {'Standalone LLM':<14} | {'Naive RAG':<12} | {'Advanced CRAG':<14}")
    print("-" * 75)
    print(f"{'RAGAS Faithfulness':<28} | {b_sum['mean_ragas_faithfulness']:<14.3f} | {n_sum['mean_ragas_faithfulness']:<12.3f} | {c_sum['mean_ragas_faithfulness']:<14.3f}")
    print(f"{'RAGAS Answer Relevance':<28} | {b_sum['mean_ragas_answer_relevance']:<14.3f} | {n_sum['mean_ragas_answer_relevance']:<12.3f} | {c_sum['mean_ragas_answer_relevance']:<14.3f}")
    print(f"{'RAGAS Context Precision':<28} | {b_sum['mean_ragas_context_precision']:<14.3f} | {n_sum['mean_ragas_context_precision']:<12.3f} | {c_sum['mean_ragas_context_precision']:<14.3f}")
    print(f"{'RAGAS Context Recall':<28} | {b_sum['mean_ragas_context_recall']:<14.3f} | {n_sum['mean_ragas_context_recall']:<12.3f} | {c_sum['mean_ragas_context_recall']:<14.3f}")
    print("=" * 75)
    print("                 OFFICIAL TRULENS RAG TRIAD SCORECARD (0.0 to 1.0)        ")
    print("=" * 75)
    print(f"{'Triad Pillar':<28} | {'Standalone LLM':<14} | {'Naive RAG':<12} | {'Advanced CRAG':<14}")
    print("-" * 75)
    print(f"{'1. Context Relevance':<28} | {b_sum['mean_truelens_context_relevance']:<14.3f} | {n_sum['mean_truelens_context_relevance']:<12.3f} | {c_sum['mean_truelens_context_relevance']:<14.3f}")
    print(f"{'2. Groundedness':<28} | {b_sum['mean_truelens_groundedness']:<14.3f} | {n_sum['mean_truelens_groundedness']:<12.3f} | {c_sum['mean_truelens_groundedness']:<14.3f}")
    print(f"{'3. Answer Relevance':<28} | {b_sum['mean_truelens_answer_relevance']:<14.3f} | {n_sum['mean_truelens_answer_relevance']:<12.3f} | {c_sum['mean_truelens_answer_relevance']:<14.3f}")
    print("-" * 75)
    print(f"{'Overall RAG Triad Score':<28} | {b_sum['mean_truelens_rag_triad_score']:<14.3f} | {n_sum['mean_truelens_rag_triad_score']:<12.3f} | {c_sum['mean_truelens_rag_triad_score']:<14.3f}")
    print(f"{'Hallucination Rate':<28} | {b_sum['hallucination_rate_percent']:<13.1f}% | {n_sum['hallucination_rate_percent']:<11.1f}% | {c_sum['hallucination_rate_percent']:<13.1f}%")
    print("=" * 75)
    print(f" >>> CRAG Hallucination Reduction vs Baseline: {red_vs_base}% <<<")
    print(f" >>> CRAG Hallucination Reduction vs Naive RAG: {red_vs_naive}% <<<")
    print("=" * 75)

    return report


if __name__ == "__main__":
    run_ragas_truelens_benchmark()
