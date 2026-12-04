"""API endpoint tests using FastAPI TestClient."""

from fastapi.testclient import TestClient
from src.api.app import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["indexed_documents_count"] >= 10


def test_documents_endpoint():
    response = client.get("/documents")
    assert response.status_code == 200
    data = response.json()
    assert data["count"] >= 10
    assert len(data["documents"]) >= 10


def test_dataset_endpoint():
    response = client.get("/dataset")
    assert response.status_code == 200
    data = response.json()
    assert data["count"] >= 10
    assert len(data["dataset"]) >= 10


def test_crag_query_endpoint():
    payload = {
        "query": "What is the critical potassium threshold before insulin in DKA?",
        "ground_truth": "3.3 mEq/L"
    }
    response = client.post("/query/crag", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert data["retrieval_action"] == "CORRECT"


def test_compare_endpoint():
    payload = {
        "query": "In a patient with eGFR of 24, can Metformin be given?",
        "ground_truth": "Contraindicated in eGFR < 30."
    }
    response = client.post("/query/compare", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "comparison" in data
    assert "standalone_llm" in data["comparison"]
    assert "naive_rag" in data["comparison"]
    assert "advanced_crag" in data["comparison"]
