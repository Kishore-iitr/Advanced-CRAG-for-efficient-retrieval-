"""Unit tests for CRAG Evaluators (Retrieval, Knowledge Refinement, Hallucination)."""

from langchain_core.documents import Document
from src.evaluators.retrieval_evaluator import RetrievalEvaluator
from src.evaluators.knowledge_refiner import get_knowledge_refiner
from src.evaluators.hallucination_evaluator import get_hallucination_evaluator


def test_retrieval_evaluator_correct():
    evaluator = RetrievalEvaluator()
    query = "What is the serum potassium threshold in DKA before insulin?"
    doc = Document(
        page_content="In Diabetic Ketoacidosis (DKA), insulin therapy must not be started if potassium is < 3.3 mEq/L.",
        metadata={"id": "dka_test", "retrieval_score": 0.9}
    )

    result = evaluator.evaluate_retrieval(query, [doc])
    assert result["action"] == "CORRECT"
    assert result["confidence"] >= 0.65


def test_retrieval_evaluator_incorrect():
    evaluator = RetrievalEvaluator()
    # Query completely outside the document
    query = "What is the primary insect vector of Oropouche virus?"
    doc = Document(
        page_content="STEMI patients need PCI within 90 minutes. Aspirin 325 mg is indicated.",
        metadata={"id": "stemi_test", "retrieval_score": 0.1}
    )

    result = evaluator.evaluate_retrieval(query, [doc])
    assert result["action"] == "INCORRECT"
    assert result["confidence"] < 0.35


def test_knowledge_refiner():
    refiner = get_knowledge_refiner()
    query = "What is the door-to-balloon time for STEMI?"
    doc = Document(
        page_content=(
            "In STEMI patients presenting to a PCI-capable facility, target door-to-balloon time is less than 90 minutes. "
            "Hospital administrative staff must wear badges at all times. "
            "Cafeteria hours are from 7am to 9pm daily."
        ),
        metadata={"id": "stemi_noise"}
    )

    refined = refiner.refine(query, [doc])
    assert "90 minutes" in refined
    assert "Cafeteria hours" not in refined


def test_hallucination_evaluator_detection():
    evaluator = get_hallucination_evaluator()
    query = "Can Metformin be given with eGFR of 24?"
    context = "Metformin is strictly contraindicated in patients with an eGFR < 30 mL/min/1.73m2."
    
    # Hallucinated answer
    bad_answer = "Metformin may be cautiously continued at 500 mg daily."
    bad_res = evaluator.evaluate(query, context, bad_answer)
    assert bad_res["is_hallucinated"] is True
    assert bad_res["faithfulness_score"] < 0.5

    # Grounded faithful answer
    good_answer = "No, Metformin is contraindicated because the eGFR is below 30 mL/min/1.73m2."
    good_res = evaluator.evaluate(query, context, good_answer)
    assert good_res["is_hallucinated"] is False
    assert good_res["faithfulness_score"] >= 0.8
