"""
Vector Store and Hybrid Document Retrieval module.
Implements BM25 + TF-IDF Cosine semantic search over the medical textbook knowledge base.
Provides fast, zero-dependency, local hybrid retrieval with Reciprocal Rank Fusion (RRF).
"""

import json
import logging
import re
from typing import List, Dict, Any, Tuple
from pathlib import Path
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

from src.config import settings

logger = logging.getLogger(__name__)


def tokenize(text: str) -> List[str]:
    """Tokenize text into lowercase alphanumeric tokens for BM25."""
    return re.findall(r"\b\w+\b", text.lower())


class MedicalKnowledgeRetriever:
    """
    Hybrid retriever combining BM25 keyword matching and TF-IDF Cosine semantic similarity.
    Indexes medical textbook chapters with rich clinical metadata.
    """

    def __init__(self, knowledge_path: Path = settings.knowledge_base_path):
        self.knowledge_path = knowledge_path
        self.documents: List[Document] = []
        self.bm25: BM25Okapi = None
        self.tfidf_vectorizer: TfidfVectorizer = None
        self.tfidf_matrix = None
        self._load_and_index()

    def _load_and_index(self):
        """Loads medical knowledge base JSON and builds indexes."""
        if not self.knowledge_path.exists():
            raise FileNotFoundError(f"Knowledge base file not found at {self.knowledge_path}")

        with open(self.knowledge_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.documents = []
        corpus_texts = []
        tokenized_corpus = []

        for item in data:
            doc_text = f"{item['title']}. {item['content']}"
            metadata = {
                "id": item["id"],
                "topic": item.get("topic", "General"),
                "subtopic": item.get("subtopic", ""),
                "title": item.get("title", ""),
            }
            doc = Document(page_content=doc_text, metadata=metadata)
            self.documents.append(doc)
            corpus_texts.append(doc_text)
            tokenized_corpus.append(tokenize(doc_text))

        # Build BM25 Index
        self.bm25 = BM25Okapi(tokenized_corpus)

        # Build TF-IDF Semantic Index
        self.tfidf_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            max_df=0.9,
            min_df=1
        )
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(corpus_texts)
        logger.info(f"Indexed {len(self.documents)} medical textbook chapters into Hybrid Retriever.")

    def retrieve(self, query: str, top_k: int = 3) -> List[Document]:
        """
        Retrieves top-k documents using Hybrid RRF (Reciprocal Rank Fusion).
        """
        if not self.documents:
            return []

        # 1. BM25 Retrieval
        tokenized_query = tokenize(query)
        bm25_scores = self.bm25.get_scores(tokenized_query)
        bm25_ranking = np.argsort(bm25_scores)[::-1]

        # 2. TF-IDF Cosine Retrieval
        query_vec = self.tfidf_vectorizer.transform([query])
        cosine_scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        cosine_ranking = np.argsort(cosine_scores)[::-1]

        # 3. Reciprocal Rank Fusion (RRF)
        # RRF_score = sum(1 / (k + rank))
        rrf_k = 60
        combined_scores = np.zeros(len(self.documents))

        for rank, idx in enumerate(bm25_ranking):
            if bm25_scores[idx] > 0:
                combined_scores[idx] += 1.0 / (rrf_k + rank + 1)

        for rank, idx in enumerate(cosine_ranking):
            if cosine_scores[idx] > 0.05:
                combined_scores[idx] += 1.0 / (rrf_k + rank + 1)

        top_indices = np.argsort(combined_scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            doc = self.documents[idx]
            # Attach retrieval confidence score into metadata
            # Normalize score to 0.0-1.0 range
            max_score = combined_scores[top_indices[0]] if combined_scores[top_indices[0]] > 0 else 1.0
            norm_score = float(combined_scores[idx] / max_score) if max_score > 0 else 0.0
            doc_copy = Document(
                page_content=doc.page_content,
                metadata={
                    **doc.metadata,
                    "retrieval_score": round(norm_score, 3),
                    "bm25_raw": round(float(bm25_scores[idx]), 3),
                    "cosine_raw": round(float(cosine_scores[idx]), 3),
                }
            )
            results.append(doc_copy)

        return results

    def get_all_documents(self) -> List[Dict[str, Any]]:
        """Returns metadata and previews of all indexed documents."""
        return [
            {
                "id": doc.metadata.get("id"),
                "topic": doc.metadata.get("topic"),
                "subtopic": doc.metadata.get("subtopic"),
                "title": doc.metadata.get("title"),
                "content_preview": doc.page_content[:200] + "...",
            }
            for doc in self.documents
        ]


# Singleton instance
retriever_instance = MedicalKnowledgeRetriever()

def get_retriever() -> MedicalKnowledgeRetriever:
    return retriever_instance
