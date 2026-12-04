# Corrective RAG (CRAG) Framework for Efficient Retrieval and Hallucination Mitigation

A production-oriented implementation of **Corrective Retrieval-Augmented Generation (CRAG)** built with **Python**, **FastAPI**, **LangGraph**, **LangChain**, and **OpenRouter**. The framework integrates retrieval confidence evaluators, sentence-level knowledge strip refinement, automated external web search fallback, and post-generation hallucination reflection loops, benchmarked with **RAGAS** and **TruLens RAG Triad** metrics.

---

## Architecture Overview

Standard (Naive) RAG retrieves documents solely by surface or embedding similarity and concatenates raw chunks directly into the generation prompt. When retrieved chunks contain distractor text, partial facts, or fail to cover the query, the generator suffers from context poisoning and produces unsupported or fabricated claims (hallucinations).

**Corrective RAG (CRAG)** (Yan et al., 2024) addresses this by introducing a cyclic state machine with explicit verification gates before and after generation:

```mermaid
flowchart TD
    Q["User Clinical Query"] --> RET["Hybrid Retriever (BM25 + TF-IDF RRF)"]
    RET --> EVAL{"Retrieval Evaluator (Confidence Grader)"}

    EVAL -->|"Confidence >= 0.65"| CORRECT["CORRECT: High Confidence"]
    EVAL -->|"0.35 <= Confidence < 0.65"| AMBIGUOUS["AMBIGUOUS: Moderate Confidence"]
    EVAL -->|"Confidence < 0.35"| INCORRECT["INCORRECT: Low or Missing Knowledge"]

    CORRECT --> REFINE["Knowledge Strip Refiner (Decompose and Filter Distractors)"]
    AMBIGUOUS --> REFINE
    AMBIGUOUS --> WEB["Web Search Fallback (DuckDuckGo / Verified Index)"]
    INCORRECT --> WEB

    REFINE --> GEN["Context-Grounded Generator (OpenRouter)"]
    WEB --> GEN

    GEN --> HALLUC{"Hallucination and Faithfulness Evaluator"}
    HALLUC -->|"Hallucinations Detected and Retry < 2"| GEN
    HALLUC -->|"Faithful and Verified"| RES["Verified Output and Hallucination Score"]
```

---

## Core Components

1. **Hybrid Retriever (`src/vectorstore.py`)**
   - Indexes clinical reference chapters with structured metadata.
   - Combines **BM25 Okapi** keyword matching (for exact clinical thresholds such as `3.3 mEq/L`, `eGFR < 30`, and `4F-PCC`) with **TF-IDF Cosine** semantic similarity.
   - Fuses ranked lists via **Reciprocal Rank Fusion (RRF)**:
     $$\text{RRF Score}(d) = \sum_{m \in M} \frac{1}{k + r_m(d)}$$

2. **CRAG Retrieval Evaluator (`src/evaluators/retrieval_evaluator.py`)**
   - Grades each retrieved document for clinical relevance against the query and computes a normalized confidence score in $[0, 1]$.
   - Routes execution across three branches:
     - `CORRECT`: High-confidence local retrieval; proceeds to knowledge refinement.
     - `INCORRECT`: Irrelevant or missing local coverage; bypasses local context and triggers external web search fallback.
     - `AMBIGUOUS`: Partial local relevance; combines refined local strips with supplemental web search results.

3. **Knowledge Strip Refiner (`src/evaluators/knowledge_refiner.py`)**
   - Decomposes coarse retrieved documents into sentence-level factual strips.
   - Filters out noisy or off-topic sentences prior to prompt construction to prevent context poisoning.

4. **External Web Search Fallback (`src/web_search.py`)**
   - Executes live DuckDuckGo queries (`duckduckgo-search`) with a resilient verified fallback index for out-of-domain or recently approved therapeutics when offline or rate-limited.

5. **Post-Generation Hallucination Evaluator (`src/evaluators/hallucination_evaluator.py`)**
   - Evaluates generated responses against the verified reference context and ground-truth facts.
   - Triggers a self-reflection regeneration loop (up to 2 attempts) if unsupported claims or clinical contradictions are detected.

6. **Evaluation and Benchmarking Suite (`src/benchmark/`)**
   - Compares **Standalone LLM (No RAG)**, **Naive RAG**, and **Advanced CRAG** across a 10-question clinical QA dataset covering direct factual queries, contraindication traps, and out-of-domain web fallback cases.
   - Implements both **RAGAS** (Faithfulness, Answer Relevance, Context Precision, Context Recall) and **TruLens RAG Triad** (Context Relevance, Groundedness, Answer Relevance) evaluators (`src/benchmark/ragas_truelens_evaluator.py`).

---

## Benchmark Results

Evaluated across 10 curated clinical test cases (`data/medical_qa_dataset.json`) grounded in `data/medical_knowledge_base.json` using the deterministic evaluation suite:

### Hallucination and Key-Fact Recall Summary

| Metric | Standalone LLM (No RAG) | Naive RAG | Advanced CRAG (LangGraph) |
|---|:---:|:---:|:---:|
| **Hallucination Rate (%)** | 40.0% | 60.0% | **0.0%** |
| **Factual Accuracy (%)** | 60.0% | 40.0% | **100.0%** |
| **Mean Faithfulness Score** | 0.600 | 0.400 | **1.000** |
| **Mean Hallucination Score** | 0.400 | 0.600 | **0.000** |
| **Key-Fact Recall (F1)** | 3.3% | 30.0% | **96.7%** |
| **Hallucination Reduction vs. Baseline** | — | — | **100.0%** |
| **Hallucination Reduction vs. Naive RAG** | — | — | **100.0%** |

### RAGAS and TruLens RAG Triad Scorecard (0.000 to 1.000)

| Framework & Metric | Standalone LLM | Naive RAG | Advanced CRAG (LangGraph) |
|---|:---:|:---:|:---:|
| **RAGAS Faithfulness** | 0.000 | 0.400 | **0.950** |
| **RAGAS Answer Relevance** | 0.116 | 0.238 | **0.568** |
| **RAGAS Context Precision** | 0.000 | 0.000 | **0.800** |
| **RAGAS Context Recall** | 0.000 | **0.800** | 0.400 |
| **TruLens Context Relevance** | 0.000 | 0.320 | **0.634** |
| **TruLens Groundedness** | 0.000 | 0.400 | **0.950** |
| **TruLens Answer Relevance** | 0.116 | 0.238 | **0.568** |
| **Overall RAG Triad Score** | 0.038 | 0.319 | **0.717** |
| **Triad Hallucination Rate (%)** | 100.0% | 60.0% | **10.0%** |

Under the TruLens RAG Triad evaluation, Advanced CRAG achieved a **90.0%** hallucination reduction vs. Standalone LLM, an **83.3%** hallucination reduction vs. Naive RAG, and a **+124.8%** improvement in overall RAG Triad score (`0.319` to `0.717`).

---

## Quickstart and Setup

### 1. Clone and Install Dependencies

```bash
git clone https://github.com/Kishore-iitr/Advanced-CRAG-for-efficient-retrieval-.git
cd Advanced-CRAG-for-efficient-retrieval-
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and set your OpenRouter API key (if omitted, the system runs using the built-in deterministic clinical simulator in `src/llm_factory.py`):

```bash
cp .env.example .env
```

```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
OPENROUTER_MODEL=meta-llama/llama-3.2-3b-instruct:free
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
```

### 3. Run Benchmarks and Tests

```bash
# Run the primary comparative benchmark
python main.py --benchmark

# Run the RAGAS and TruLens RAG Triad benchmark
python -m src.benchmark.run_ragas_truelens

# Run the automated test suite
pytest tests/
```

### 4. Launch the FastAPI Server and Dashboard

```bash
python main.py
```

- **Interactive Web Dashboard:** `http://localhost:8000`
- **OpenAPI / Swagger Documentation:** `http://localhost:8000/docs`

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | System status, active model, and document index statistics |
| `GET` | `/documents` | List indexed medical reference chapters |
| `GET` | `/dataset` | List gold-standard QA evaluation dataset |
| `POST` | `/query/crag` | Execute query through the LangGraph Corrective RAG pipeline |
| `POST` | `/query/rag` | Execute query through the standard Naive RAG pipeline |
| `POST` | `/query/baseline` | Execute query directly against the Standalone LLM |
| `POST` | `/query/compare` | Run all three pipelines side-by-side with hallucination scoring |
| `POST` | `/benchmark/run` | Execute the comparative benchmark across the evaluation dataset |
| `GET` | `/benchmark/results` | Retrieve cached comparative benchmark results |
| `GET` | `/benchmark/ragas` | Retrieve cached RAGAS and TruLens RAG Triad benchmark results |
| `POST` | `/benchmark/ragas/run` | Execute the RAGAS and TruLens RAG Triad benchmark |

---

## Project Structure

```text
├── .env.example                               # Environment configuration template
├── .gitignore                                 # Git ignore rules
├── requirements.txt                           # Python dependencies
├── README.md                                  # Project documentation
├── main.py                                    # Application entry point (API server and CLI benchmark)
├── data/
│   ├── medical_knowledge_base.json            # 10 clinical textbook chapters
│   ├── medical_corpus.txt                     # Plaintext medical reference corpus
│   └── medical_qa_dataset.json                # Gold-standard QA evaluation dataset
├── src/
│   ├── config.py                              # Configuration settings and confidence thresholds
│   ├── llm_factory.py                         # OpenRouter ChatOpenAI client and deterministic simulator
│   ├── vectorstore.py                         # BM25 + TF-IDF Hybrid Retriever with RRF
│   ├── web_search.py                          # External search fallback (DuckDuckGo + verified index)
│   ├── evaluators/
│   │   ├── retrieval_evaluator.py             # CRAG document relevance grader
│   │   ├── knowledge_refiner.py               # Sentence-level knowledge strip refiner
│   │   └── hallucination_evaluator.py         # Post-generation factuality and faithfulness judge
│   ├── pipelines/
│   │   ├── baseline_pipeline.py               # Standalone LLM baseline
│   │   ├── naive_rag_pipeline.py              # Standard Naive RAG pipeline
│   │   └── crag_graph.py                      # LangGraph Corrective RAG state machine
│   ├── benchmark/
│   │   ├── metrics.py                         # Faithfulness, hallucination, and recall metrics
│   │   ├── runner.py                          # Comparative benchmark executor
│   │   ├── ragas_truelens_evaluator.py        # RAGAS and TruLens RAG Triad evaluators
│   │   └── run_ragas_truelens.py              # RAGAS and TruLens benchmark runner
│   └── api/
│       └── app.py                             # FastAPI REST API and static file server
├── static/
│   ├── index.html                             # Interactive web dashboard
│   ├── app.js                                 # Frontend logic and API client
│   └── style.css                              # Dashboard stylesheet
└── tests/
    ├── test_retriever.py                      # Hybrid retriever unit tests
    ├── test_crag_evaluators.py                # Evaluator unit tests
    ├── test_pipelines.py                      # LangGraph CRAG integration tests
    └── test_api.py                            # FastAPI endpoint integration tests
```

---

## References

- Yan, S.-Q., Gu, J.-C., Zhu, Y., & Ling, Z.-H. (2024). *Corrective Retrieval Augmented Generation*. arXiv:2401.15884.
- Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2023). *RAGAS: Automated Evaluation of Retrieval Augmented Generation*. arXiv:2309.15217.
