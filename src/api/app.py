"""
FastAPI Application for Corrective RAG (CRAG) Framework.
Exposes REST endpoints for:
- Querying Advanced CRAG, Naive RAG, and Standalone Baseline
- Side-by-side comparison with hallucination scoring
- Running and inspecting benchmark evaluations
- Interactive web dashboard UI
"""

import json
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from src.config import settings
from src.pipelines.baseline_pipeline import get_baseline_pipeline
from src.pipelines.naive_rag_pipeline import get_naive_rag_pipeline
from src.pipelines.crag_graph import get_crag_graph
from src.vectorstore import get_retriever
from src.benchmark.runner import get_benchmark_runner

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Corrective RAG (CRAG) Medical Intelligence Engine",
    description="Production implementation of LangGraph Corrective RAG with retrieval evaluators and hallucination mitigation.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files for dashboard UI
STATIC_DIR = Path(__file__).resolve().parent.parent.parent / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# --- PYDANTIC SCHEMAS ---

class QueryRequest(BaseModel):
    query: str = Field(..., description="Clinical medical query")
    ground_truth: Optional[str] = Field(None, description="Expected clinical facts or guidelines")


class BenchmarkRequest(BaseModel):
    sample_limit: Optional[int] = Field(None, description="Optional limit of test questions (default: all)")


# --- API ENDPOINTS ---

@app.get("/")
def serve_index():
    """Serves the interactive web dashboard."""
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"message": "CRAG API is running. UI dashboard at /static/index.html"}


@app.get("/health")
def health_check():
    """Returns system status, active LLM model, and indexed documents."""
    retriever = get_retriever()
    is_live_key = bool(settings.openrouter_api_key and settings.openrouter_api_key != "your_openrouter_api_key_here")
    return {
        "status": "healthy",
        "openrouter_model": settings.openrouter_model,
        "llm_backend": "OpenRouter API (Live)" if is_live_key else "High-Fidelity Medical Simulator (Offline/Deterministic)",
        "openrouter_configured": is_live_key,
        "indexed_documents_count": len(retriever.documents),
        "thresholds": {
            "correct_threshold": settings.threshold_correct,
            "incorrect_threshold": settings.threshold_incorrect,
        }
    }


@app.get("/documents")
def get_indexed_documents():
    """Returns all medical textbook chapters in the knowledge base."""
    retriever = get_retriever()
    return {"count": len(retriever.documents), "documents": retriever.get_all_documents()}


@app.get("/dataset")
def get_evaluation_dataset():
    """Returns the gold-standard medical QA evaluation dataset."""
    runner = get_benchmark_runner()
    data = runner.load_dataset()
    return {"count": len(data), "dataset": data}


@app.post("/query/crag")
def query_crag(request: QueryRequest):
    """Executes Advanced Corrective RAG pipeline via LangGraph."""
    try:
        pipeline = get_crag_graph()
        result = pipeline.run(query=request.query, ground_truth=request.ground_truth)
        return result
    except Exception as e:
        logger.error(f"Error in CRAG query: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query/rag")
def query_naive_rag(request: QueryRequest):
    """Executes standard Naive RAG pipeline."""
    try:
        pipeline = get_naive_rag_pipeline()
        result = pipeline.run(query=request.query, ground_truth=request.ground_truth)
        return result
    except Exception as e:
        logger.error(f"Error in Naive RAG query: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query/baseline")
def query_baseline(request: QueryRequest):
    """Executes Standalone LLM Baseline query without retrieval."""
    try:
        pipeline = get_baseline_pipeline()
        result = pipeline.run(query=request.query, ground_truth=request.ground_truth)
        return result
    except Exception as e:
        logger.error(f"Error in Baseline query: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query/compare")
def compare_pipelines(request: QueryRequest):
    """
    Runs a clinical query through all 3 architectures:
    1. Standalone LLM Baseline
    2. Standard Naive RAG
    3. Advanced Corrective RAG (CRAG)
    Returns side-by-side answers, hallucination scores, and decision traces.
    """
    try:
        base_pipe = get_baseline_pipeline()
        rag_pipe = get_naive_rag_pipeline()
        crag_pipe = get_crag_graph()

        baseline_res = base_pipe.run(query=request.query, ground_truth=request.ground_truth)
        naive_res = rag_pipe.run(query=request.query, ground_truth=request.ground_truth)
        crag_res = crag_pipe.run(query=request.query, ground_truth=request.ground_truth)

        return {
            "query": request.query,
            "ground_truth": request.ground_truth,
            "comparison": {
                "standalone_llm": {
                    "answer": baseline_res["answer"],
                    "faithfulness_score": baseline_res["faithfulness_score"],
                    "hallucination_score": baseline_res["hallucination_score"],
                    "is_hallucinated": baseline_res["is_hallucinated"],
                    "latency_seconds": baseline_res["latency_seconds"],
                    "reasoning": baseline_res.get("eval_reasoning"),
                },
                "naive_rag": {
                    "answer": naive_res["answer"],
                    "faithfulness_score": naive_res["faithfulness_score"],
                    "hallucination_score": naive_res["hallucination_score"],
                    "is_hallucinated": naive_res["is_hallucinated"],
                    "latency_seconds": naive_res["latency_seconds"],
                    "retrieved_docs_count": len(naive_res.get("retrieved_documents", [])),
                    "reasoning": naive_res.get("eval_reasoning"),
                },
                "advanced_crag": {
                    "answer": crag_res["answer"],
                    "retrieval_action": crag_res["retrieval_action"],
                    "retrieval_confidence": crag_res["retrieval_confidence"],
                    "web_search_used": crag_res["web_search_used"],
                    "faithfulness_score": crag_res["faithfulness_score"],
                    "hallucination_score": crag_res["hallucination_score"],
                    "is_hallucinated": crag_res["is_hallucinated"],
                    "latency_seconds": crag_res["latency_seconds"],
                    "reasoning": crag_res.get("hallucination_reasoning"),
                    "trace": crag_res.get("trace", []),
                }
            }
        }
    except Exception as e:
        logger.error(f"Error in comparison query: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/benchmark/run")
def run_benchmark(request: Optional[BenchmarkRequest] = None):
    """Executes benchmark across evaluation dataset questions."""
    limit = request.sample_limit if request else None
    runner = get_benchmark_runner()
    results = runner.run_benchmark(sample_limit=limit)
    return results


@app.get("/benchmark/results")
def get_benchmark_results():
    """Retrieves cached benchmark report or runs a new one if not yet cached."""
    if settings.benchmark_cache_path.exists():
        with open(settings.benchmark_cache_path, "r", encoding="utf-8") as f:
            return json.load(f)
    else:
        # Run benchmark
        runner = get_benchmark_runner()
        return runner.run_benchmark()


@app.get("/benchmark/ragas")
def get_ragas_truelens_results():
    """Retrieves or executes the official RAGAS and TruLens RAG Triad benchmark."""
    from src.benchmark.run_ragas_truelens import run_ragas_truelens_benchmark, RAGAS_BENCHMARK_PATH
    if RAGAS_BENCHMARK_PATH.exists():
        with open(RAGAS_BENCHMARK_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return run_ragas_truelens_benchmark()


@app.post("/benchmark/ragas/run")
def trigger_ragas_truelens_benchmark():
    """Forces execution of the RAGAS and TruLens RAG Triad benchmark."""
    from src.benchmark.run_ragas_truelens import run_ragas_truelens_benchmark
    return run_ragas_truelens_benchmark()
