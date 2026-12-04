"""
Configuration settings for the Corrective RAG (CRAG) system.
Handles OpenRouter API keys, model parameters, retrieval thresholds, and paths.
"""

import os
from pathlib import Path
from pydantic import BaseModel
from dotenv import load_dotenv

# Load environment variables from .env if present
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
BENCHMARK_DIR = BASE_DIR / "benchmark_runs"
BENCHMARK_DIR.mkdir(exist_ok=True)

class Settings(BaseModel):
    # LLM Settings (OpenRouter by default)
    openrouter_api_key: str = os.getenv("OPENROUTER_API_KEY", "")
    openrouter_model: str = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.2-3b-instruct:free")
    openrouter_base_url: str = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    temperature: float = 0.0
    
    # CRAG Retrieval Evaluator Thresholds (Canonical CRAG Paper)
    # Score >= threshold_correct -> CORRECT (Refine Knowledge)
    # Score < threshold_incorrect -> INCORRECT (Web Search / Fallback)
    # In between -> AMBIGUOUS (Combine Internal Refinement + Web Search)
    threshold_correct: float = float(os.getenv("CRAG_CONFIDENCE_THRESHOLD_HIGH", "0.65"))
    threshold_incorrect: float = float(os.getenv("CRAG_CONFIDENCE_THRESHOLD_LOW", "0.35"))
    
    # Retrieval Settings
    top_k_documents: int = 3
    max_web_search_results: int = 3
    
    # File Paths
    knowledge_base_path: Path = DATA_DIR / "medical_knowledge_base.json"
    qa_dataset_path: Path = DATA_DIR / "medical_qa_dataset.json"
    corpus_text_path: Path = DATA_DIR / "medical_corpus.txt"
    benchmark_cache_path: Path = BENCHMARK_DIR / "latest_benchmark.json"

settings = Settings()
