"""
Knowledge Refinement module for Corrective RAG (CRAG).
Decomposes retrieved documents into fine-grained knowledge strips (sentences/clauses),
evaluates their semantic relevance to the query, filters out noise and distractors,
and reconstructs an ultra-dense, fact-rich context.
"""

import re
import logging
from typing import List
from langchain_core.documents import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

logger = logging.getLogger(__name__)


class KnowledgeRefiner:
    """
    Decomposes coarse-grained documents into fine-grained knowledge strips
    and filters out irrelevant or distractor sentences to prevent context poisoning.
    """

    def __init__(self, strip_relevance_threshold: float = 0.15):
        self.strip_relevance_threshold = strip_relevance_threshold

    def decompose_into_strips(self, text: str) -> List[str]:
        """Splits a document text into sentence-level knowledge strips."""
        # Split on sentence boundaries (period, question mark, exclamation followed by space)
        raw_sentences = re.split(r'(?<=[.!?])\s+', text)
        strips = [s.strip() for s in raw_sentences if len(s.strip()) > 15]
        return strips

    def refine(self, query: str, documents: List[Document]) -> str:
        """
        Decomposes documents into strips, computes relevance scores against the query,
        and keeps only high-confidence strips.
        """
        if not documents:
            return ""

        all_strips = []
        for doc in documents:
            strips = self.decompose_into_strips(doc.page_content)
            all_strips.extend(strips)

        if not all_strips:
            return "\n\n".join([doc.page_content for doc in documents])

        # Compute semantic similarity between query and each strip
        try:
            vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            tfidf_matrix = vectorizer.fit_transform([query] + all_strips)
            query_vec = tfidf_matrix[0:1]
            strip_vecs = tfidf_matrix[1:]

            scores = cosine_similarity(query_vec, strip_vecs).flatten()

            # Filter strips above threshold
            refined_strips = []
            for idx, score in enumerate(scores):
                if score >= self.strip_relevance_threshold:
                    refined_strips.append((score, all_strips[idx]))

            # If no strip passes the strict threshold, retain top 3 scoring strips
            if not refined_strips:
                top_indices = np.argsort(scores)[::-1][:3]
                refined_strips = [(scores[i], all_strips[i]) for i in top_indices if scores[i] > 0.0]

            if not refined_strips:
                # Ultimate fallback to first 2 strips
                refined_strips = [(1.0, s) for s in all_strips[:3]]

            # Sort strips by original occurrence order or score
            refined_text = " ".join([strip for _, strip in refined_strips])
            logger.info(f"Refined {len(all_strips)} raw strips down to {len(refined_strips)} key facts.")
            return refined_text

        except Exception as e:
            logger.warning(f"Error during knowledge strip refinement: {e}. Returning raw content.")
            return "\n\n".join([doc.page_content for doc in documents[:2]])


# Singleton instance
refiner_instance = KnowledgeRefiner()

def get_knowledge_refiner() -> KnowledgeRefiner:
    return refiner_instance
