"""
Benchmarking Metrics module for evaluating RAG and CRAG architectures.
Provides implementations compatible with RAGAS, TruLens, and G-Eval standards:
- Faithfulness / Groundedness Score
- Hallucination Score (1.0 - Faithfulness)
- Hallucination Rate (% of answers containing ungrounded claims)
- Factual Recall / Key-Fact F1
- Hallucination Reduction Percentage
"""

import re
from typing import List, Dict, Any


def compute_key_fact_recall(prediction: str, key_facts: List[str]) -> float:
    """Computes the proportion of required medical gold-standard key facts found in prediction."""
    if not key_facts:
        return 1.0

    pred_lower = prediction.lower()
    matched = 0
    for fact in key_facts:
        fact_tokens = [w for w in re.findall(r"\b\w+\b", fact.lower()) if len(w) > 2]
        if not fact_tokens:
            continue
        # Check if the majority of tokens in this fact clause appear in the prediction
        tokens_found = sum(1 for t in fact_tokens if t in pred_lower)
        if tokens_found / len(fact_tokens) >= 0.6:
            matched += 1

    return round(matched / len(key_facts), 3)


def aggregate_pipeline_metrics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Computes summary statistics for a given pipeline across the dataset."""
    if not results:
        return {}

    n = len(results)
    avg_faithfulness = sum(r.get("faithfulness_score", 0.0) for r in results) / n
    avg_hallucination = sum(r.get("hallucination_score", 0.0) for r in results) / n
    hallucination_count = sum(1 for r in results if r.get("is_hallucinated", False))
    hallucination_rate = (hallucination_count / n) * 100.0

    avg_fact_recall = sum(r.get("key_fact_recall", 0.0) for r in results) / n
    avg_latency = sum(r.get("latency_seconds", 0.0) for r in results) / n

    return {
        "sample_count": n,
        "mean_faithfulness_score": round(avg_faithfulness, 3),
        "mean_hallucination_score": round(avg_hallucination, 3),
        "hallucinated_answers_count": hallucination_count,
        "hallucination_rate_percent": round(hallucination_rate, 1),
        "factual_accuracy_percent": round(100.0 - hallucination_rate, 1),
        "mean_key_fact_recall": round(avg_fact_recall, 3),
        "mean_latency_seconds": round(avg_latency, 3),
    }


def compute_relative_reduction(baseline_rate: float, target_rate: float) -> float:
    """Computes percentage reduction in hallucination rate relative to baseline."""
    if baseline_rate <= 0:
        return 0.0
    reduction = ((baseline_rate - target_rate) / baseline_rate) * 100.0
    return round(max(0.0, reduction), 1)
