"""
Corrective RAG (CRAG) Pipeline implemented with LangGraph.
Architected according to Yan et al., 2024 (Corrective Retrieval Augmented Generation).

Workflow:
1. Retrieve: Retrieves top-k documents from medical knowledge base.
2. Grade Documents: Evaluates document relevance confidence.
   -> Decisions:
      - CORRECT (high confidence): Refine knowledge strips -> Generate.
      - INCORRECT (low confidence / missing): Rewrite query -> Web Search -> Generate.
      - AMBIGUOUS (moderate / partial): Refine internal strips AND supplement with Web Search -> Generate.
3. Generate: Context-grounded generation.
4. Evaluate Hallucinations: Verifies factuality against context; loops back to re-generate if hallucinations detected.
"""

import time
import logging
from typing import TypedDict, List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END

from src.config import settings
from src.llm_factory import get_llm
from src.vectorstore import get_retriever
from src.web_search import get_web_searcher
from src.evaluators.retrieval_evaluator import RetrievalEvaluator
from src.evaluators.knowledge_refiner import get_knowledge_refiner
from src.evaluators.hallucination_evaluator import get_hallucination_evaluator

logger = logging.getLogger(__name__)


class CRAGState(TypedDict):
    query: str
    documents: List[Document]
    retrieval_action: str               # "CORRECT", "INCORRECT", "AMBIGUOUS"
    retrieval_confidence: float
    graded_docs: List[Dict[str, Any]]
    refined_context: str
    web_search_needed: bool
    web_documents: List[Document]
    generation: str
    is_hallucinated: bool
    faithfulness_score: float
    hallucination_score: float
    hallucination_reasoning: str
    unsupported_claims: List[str]
    loop_count: int
    trace: List[str]
    ground_truth: Optional[str]
    latency_seconds: float


class AdvancedCRAGGraph:
    """LangGraph-driven Corrective RAG state machine."""

    def __init__(self, llm=None):
        self.llm = llm or get_llm()
        self.retriever = get_retriever()
        self.web_searcher = get_web_searcher()
        self.retrieval_evaluator = RetrievalEvaluator(llm=self.llm)
        self.knowledge_refiner = get_knowledge_refiner()
        self.hallucination_evaluator = get_hallucination_evaluator()
        self.graph = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(CRAGState)

        # Add Nodes
        workflow.add_node("retrieve", self.retrieve_node)
        workflow.add_node("grade_documents", self.grade_documents_node)
        workflow.add_node("refine_knowledge", self.refine_knowledge_node)
        workflow.add_node("web_search", self.web_search_node)
        workflow.add_node("generate", self.generate_node)
        workflow.add_node("evaluate_hallucination", self.evaluate_hallucination_node)

        # Set Entry Point
        workflow.set_entry_point("retrieve")

        # Edge: retrieve -> grade_documents
        workflow.add_edge("retrieve", "grade_documents")

        # Conditional Edge after grading documents
        workflow.add_conditional_edges(
            "grade_documents",
            self.route_after_grading,
            {
                "refine_knowledge": "refine_knowledge",
                "web_search": "web_search",
            }
        )

        # Conditional Edge after knowledge refinement
        workflow.add_conditional_edges(
            "refine_knowledge",
            self.route_after_refinement,
            {
                "web_search": "web_search",
                "generate": "generate",
            }
        )

        # Edge: web_search -> generate
        workflow.add_edge("web_search", "generate")

        # Edge: generate -> evaluate_hallucination
        workflow.add_edge("generate", "evaluate_hallucination")

        # Conditional Edge after hallucination evaluation (Reflection Loop)
        workflow.add_conditional_edges(
            "evaluate_hallucination",
            self.route_after_hallucination_check,
            {
                "regenerate": "generate",
                "end": END,
            }
        )

        return workflow.compile()

    # --- NODE IMPLEMENTATIONS ---

    def retrieve_node(self, state: CRAGState) -> Dict[str, Any]:
        query = state["query"]
        trace = list(state.get("trace", []))
        trace.append(f"[Retrieve] Fetching candidate documents for query: '{query}'")

        docs = self.retriever.retrieve(query, top_k=settings.top_k_documents)
        trace.append(f"[Retrieve] Retrieved {len(docs)} documents from medical corpus.")

        return {
            "documents": docs,
            "trace": trace,
            "web_documents": [],
            "loop_count": state.get("loop_count", 0),
        }

    def grade_documents_node(self, state: CRAGState) -> Dict[str, Any]:
        query = state["query"]
        docs = state.get("documents", [])
        trace = list(state.get("trace", []))
        trace.append("[Retrieval Evaluator] Evaluating relevance confidence of retrieved documents...")

        eval_result = self.retrieval_evaluator.evaluate_retrieval(query, docs)
        action = eval_result["action"]
        confidence = eval_result["confidence"]
        trace.append(f"[Retrieval Evaluator] Decision: {action} (Max Confidence: {confidence:.2f}). {eval_result['reasoning']}")

        web_search_needed = (action in ["INCORRECT", "AMBIGUOUS"])

        return {
            "retrieval_action": action,
            "retrieval_confidence": confidence,
            "graded_docs": eval_result["graded_docs"],
            "web_search_needed": web_search_needed,
            "trace": trace,
        }

    def refine_knowledge_node(self, state: CRAGState) -> Dict[str, Any]:
        query = state["query"]
        docs = [g["document"] for g in state.get("graded_docs", []) if g.get("grade") == "relevant" or g.get("score", 0) >= 0.4]
        if not docs:
            docs = state.get("documents", [])

        trace = list(state.get("trace", []))
        trace.append("[Knowledge Refinement] Decomposing documents into fine-grained strips and filtering noise...")

        refined_context = self.knowledge_refiner.refine(query, docs)
        trace.append(f"[Knowledge Refinement] Context distilled down to {len(refined_context)} characters of high-yield facts.")

        return {
            "refined_context": refined_context,
            "trace": trace,
        }

    def web_search_node(self, state: CRAGState) -> Dict[str, Any]:
        query = state["query"]
        trace = list(state.get("trace", []))
        action = state.get("retrieval_action", "INCORRECT")

        trace.append(f"[Web Search Fallback] Retrieval was {action}. Rewriting query and searching external web sources...")

        # Formulate search query
        search_docs = self.web_searcher.search(query)
        trace.append(f"[Web Search Fallback] Retrieved {len(search_docs)} external reference documents.")

        # Combine with existing refined context if ambiguous
        existing_context = state.get("refined_context", "")
        web_context_text = "\n\n".join([f"[External Search Source: {d.metadata.get('title', 'Web')}]: {d.page_content}" for d in search_docs])

        if existing_context:
            combined_context = f"{existing_context}\n\n[SUPPLEMENTAL EXTERNAL VERIFIED KNOWLEDGE]:\n{web_context_text}"
        else:
            combined_context = web_context_text

        return {
            "web_documents": search_docs,
            "refined_context": combined_context,
            "trace": trace,
        }

    def generate_node(self, state: CRAGState) -> Dict[str, Any]:
        query = state["query"]
        context = state.get("refined_context", "")
        loop_count = state.get("loop_count", 0)
        trace = list(state.get("trace", []))

        if loop_count > 0:
            trace.append(f"[Generate (Reflection Loop {loop_count})] Regenerating with strict anti-hallucination constraint...")
            system_prompt = (
                "You are an expert clinical medical AI. The previous generation was detected to have ungrounded claims. "
                "CRITICAL INSTRUCTION: Re-synthesize the answer using STRICTLY the provided clinical facts. "
                "Do NOT introduce any unverified dosages, medications, or lab values not present in the reference text."
            )
        else:
            trace.append("[Generate] Synthesizing context-grounded clinical response...")
            system_prompt = (
                "You are an expert clinical medical AI. Answer the question accurately and authoritatively "
                "using the provided verified reference context. Keep your response direct, precise, and factually grounded."
            )

        user_prompt = f"""Verified Medical Reference Context:
{context}

Clinical Question:
{query}

Direct, Factually Grounded Clinical Answer:"""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]

        response = self.llm.invoke(messages)
        answer = response.content.strip()

        return {
            "generation": answer,
            "loop_count": loop_count + 1,
            "trace": trace,
        }

    def evaluate_hallucination_node(self, state: CRAGState) -> Dict[str, Any]:
        query = state["query"]
        context = state.get("refined_context", "")
        generation = state.get("generation", "")
        ground_truth = state.get("ground_truth")
        trace = list(state.get("trace", []))

        trace.append("[Hallucination Evaluator] Inspecting response claims against ground-truth and context...")

        eval_result = self.hallucination_evaluator.evaluate(
            query=query,
            context=context,
            answer=generation,
            ground_truth=ground_truth
        )

        trace.append(
            f"[Hallucination Evaluator] Faithfulness: {eval_result['faithfulness_score']:.2f} | "
            f"Hallucination Score: {eval_result['hallucination_score']:.2f} | "
            f"Hallucinated: {eval_result['is_hallucinated']}"
        )

        return {
            "is_hallucinated": eval_result["is_hallucinated"],
            "faithfulness_score": eval_result["faithfulness_score"],
            "hallucination_score": eval_result["hallucination_score"],
            "hallucination_reasoning": eval_result["reasoning"],
            "unsupported_claims": eval_result["unsupported_claims"],
            "trace": trace,
        }

    # --- CONDITIONAL ROUTING FUNCTIONS ---

    def route_after_grading(self, state: CRAGState) -> str:
        action = state.get("retrieval_action", "INCORRECT")
        if action == "INCORRECT":
            return "web_search"
        else:
            return "refine_knowledge"

    def route_after_refinement(self, state: CRAGState) -> str:
        if state.get("web_search_needed", False):
            return "web_search"
        return "generate"

    def route_after_hallucination_check(self, state: CRAGState) -> str:
        # If hallucination is detected and we have not exceeded max loops, retry once
        if state.get("is_hallucinated", False) and state.get("loop_count", 0) < 2:
            return "regenerate"
        return "end"

    # --- EXECUTION ENTRYPOINT ---

    def run(self, query: str, ground_truth: Optional[str] = None) -> Dict[str, Any]:
        start_time = time.time()
        initial_state: CRAGState = {
            "query": query,
            "documents": [],
            "retrieval_action": "UNKNOWN",
            "retrieval_confidence": 0.0,
            "graded_docs": [],
            "refined_context": "",
            "web_search_needed": False,
            "web_documents": [],
            "generation": "",
            "is_hallucinated": False,
            "faithfulness_score": 1.0,
            "hallucination_score": 0.0,
            "hallucination_reasoning": "",
            "unsupported_claims": [],
            "loop_count": 0,
            "trace": [],
            "ground_truth": ground_truth,
            "latency_seconds": 0.0,
        }

        final_state = self.graph.invoke(initial_state)
        latency = round(time.time() - start_time, 3)
        final_state["latency_seconds"] = latency

        return {
            "query": query,
            "answer": final_state["generation"],
            "pipeline": "advanced_crag",
            "latency_seconds": latency,
            "retrieval_action": final_state["retrieval_action"],
            "retrieval_confidence": final_state["retrieval_confidence"],
            "web_search_used": len(final_state["web_documents"]) > 0,
            "web_documents_count": len(final_state["web_documents"]),
            "retrieved_documents_count": len(final_state["documents"]),
            "refined_context_length": len(final_state["refined_context"]),
            "faithfulness_score": final_state["faithfulness_score"],
            "hallucination_score": final_state["hallucination_score"],
            "is_hallucinated": final_state["is_hallucinated"],
            "hallucination_reasoning": final_state["hallucination_reasoning"],
            "unsupported_claims": final_state["unsupported_claims"],
            "reflection_loops": final_state["loop_count"] - 1,
            "trace": final_state["trace"],
            "refined_context": final_state["refined_context"]
        }


# Singleton instance
crag_graph_instance = AdvancedCRAGGraph()

def get_crag_graph() -> AdvancedCRAGGraph:
    return crag_graph_instance
