"""Integration tests for Pipelines: Baseline, Naive RAG, and LangGraph CRAG."""

from src.pipelines.baseline_pipeline import get_baseline_pipeline
from src.pipelines.naive_rag_pipeline import get_naive_rag_pipeline
from src.pipelines.crag_graph import get_crag_graph


def test_baseline_pipeline_runs():
    pipeline = get_baseline_pipeline()
    query = "What is the critical potassium threshold before insulin in DKA?"
    res = pipeline.run(query=query, ground_truth="3.3 mEq/L threshold.")
    assert "answer" in res
    assert res["pipeline"] == "standalone_llm"


def test_naive_rag_pipeline_runs():
    pipeline = get_naive_rag_pipeline()
    query = "What is the door-to-balloon time limit for primary PCI in STEMI?"
    res = pipeline.run(query=query, ground_truth="< 90 minutes door-to-balloon.")
    assert "answer" in res
    assert res["pipeline"] == "naive_rag"
    assert len(res["retrieved_documents"]) > 0


def test_advanced_crag_langgraph_correct_path():
    pipeline = get_crag_graph()
    query = "What is the critical serum potassium threshold below which insulin must NOT be started in DKA?"
    res = pipeline.run(query=query, ground_truth="3.3 mEq/L threshold.")
    assert res["pipeline"] == "advanced_crag"
    assert res["retrieval_action"] == "CORRECT"
    assert "3.3" in res["answer"]
    assert len(res["trace"]) >= 4
    assert res["is_hallucinated"] is False


def test_advanced_crag_langgraph_web_fallback_path():
    pipeline = get_crag_graph()
    # Out of domain query that must trigger web search fallback
    query = "What dual GIP and GLP-1 receptor agonist was FDA approved in 2022 under the trade name Mounjaro?"
    res = pipeline.run(query=query, ground_truth="Tirzepatide is a dual GIP and GLP-1 receptor agonist.")
    assert res["pipeline"] == "advanced_crag"
    assert res["retrieval_action"] == "INCORRECT"
    assert res["web_search_used"] is True
    assert "tirzepatide" in res["answer"].lower()
