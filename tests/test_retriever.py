"""Unit tests for MedicalKnowledgeRetriever (Hybrid BM25 + TF-IDF)."""

import pytest
from src.vectorstore import get_retriever


def test_retriever_initialization():
    retriever = get_retriever()
    assert len(retriever.documents) >= 10
    assert retriever.bm25 is not None
    assert retriever.tfidf_matrix is not None


def test_retriever_relevant_query():
    retriever = get_retriever()
    # Query about DKA potassium threshold
    query = "What is the critical serum potassium threshold before insulin in DKA?"
    results = retriever.retrieve(query, top_k=2)

    assert len(results) > 0
    top_doc = results[0]
    assert "potassium" in top_doc.page_content.lower()
    assert "3.3" in top_doc.page_content.lower()
    assert top_doc.metadata.get("id") == "med_endo_dka_002"


def test_retriever_stemi_query():
    retriever = get_retriever()
    query = "What is the door-to-balloon time limit for primary PCI in STEMI?"
    results = retriever.retrieve(query, top_k=2)

    assert len(results) > 0
    top_doc = results[0]
    assert "door-to-balloon" in top_doc.page_content.lower()
    assert "90 minutes" in top_doc.page_content.lower()
    assert top_doc.metadata.get("id") == "med_cardio_stemi_001"
