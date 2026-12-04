"""
Main entry point for Corrective RAG (CRAG) system.
Usage:
  python main.py             # Start FastAPI server on http://localhost:8000
  python main.py --benchmark # Run CLI evaluation benchmark
"""

import sys
import uvicorn
from src.config import settings
from src.benchmark.runner import get_benchmark_runner


def run_server():
    print("=" * 70)
    print("  CORRECTIVE RAG (CRAG) INTELLIGENCE ENGINE")
    print("  LangGraph State Machine with Retrieval Evaluators")
    print("=" * 70)
    print(f"  * Configured Model: {settings.openrouter_model}")
    print(f"  * Live OpenRouter API Key: {'Active' if settings.openrouter_api_key and settings.openrouter_api_key != 'your_openrouter_api_key_here' else 'Offline / Deterministic Simulator'}")
    print(f"  * Interactive Dashboard UI: http://localhost:8000")
    print(f"  * Swagger API Docs:        http://localhost:8000/docs")
    print("=" * 70)
    uvicorn.run("src.api.app:app", host="0.0.0.0", port=8000, reload=False)


def run_cli_benchmark():
    print("=" * 70)
    print("  RUNNING SYSTEMATIC CLINICAL BENCHMARK")
    print("  Comparing: Standalone LLM vs Naive RAG vs Advanced CRAG")
    print("=" * 70)
    runner = get_benchmark_runner()
    report = runner.run_benchmark()

    sum_data = report["executive_summary"]
    print("\n" + "=" * 70)
    print("  BENCHMARK EXECUTIVE SUMMARY")
    print("=" * 70)
    print(f"  * Standalone LLM Hallucination Rate: {sum_data['baseline_hallucination_rate_pct']}%")
    print(f"  * Naive RAG Hallucination Rate:      {sum_data['naive_rag_hallucination_rate_pct']}%")
    print(f"  * Advanced CRAG Hallucination Rate:  {sum_data['crag_hallucination_rate_pct']}%")
    print("-" * 70)
    print(f"  >>> CRAG Hallucination Reduction vs Standalone LLM: {sum_data['crag_hallucination_reduction_vs_baseline_pct']}% <<<")
    print(f"  >>> CRAG Hallucination Reduction vs Naive RAG:      {sum_data['crag_hallucination_reduction_vs_naive_pct']}% <<<")
    print("=" * 70)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--benchmark":
        run_cli_benchmark()
    else:
        run_server()
