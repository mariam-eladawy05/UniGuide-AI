# UniGuide AI — Core NLP and Agentic RAG Handover

## 1. Implementation Status

The core NLP, retrieval, RAG and autonomous agent implementation has been completed and tested.

The production Python modules and the final integrated notebook represent the final implementation. The core development notebook preserves earlier implementation experiments.

Dataset-wide evaluation, Streamlit integration and final integrated notebook execution have been completed.

## 2. Knowledge Base

| Property | Value |
|---|---|
| University | University of Florida |
| Source | Undergraduate Catalog 2025–2026 |
| Original PDF pages | 2,589 |
| Selected pages | 112 |
| Processed chunks | 299 |
| Maximum chunk size | 250 words |
| Chunk overlap | 40 words |
| Semantic passages | 563 |
| Evaluation questions | 60 |

The system uses selected historical university regulations and does not guarantee current university policy.

## 3. Implemented Files

| File | Responsibility |
|---|---|
| `src/preprocessing.py` | PDF extraction, cleaning and chunking |
| `src/retrieval.py` | Retrieval algorithms, embeddings, FAISS and contextual retrieval |
| `src/rag.py` | Baseline RAG, Gemini integration, API retries and citation validation |
| `src/agent.py` | Autonomous academic advising agent |
| `src/__init__.py` | Python package initialization |
| `tests/test_core.py` | Automated regression tests |
| `notebooks/02_Core_NLP_and_RAG.ipynb` | Implementation, experiments, explanations and visualizations |

## 4. Retrieval Algorithms

### TF-IDF

Traditional lexical retrieval using unigram and bigram features, English stop-word removal and cosine similarity.

- Documents: 299.
- Vocabulary size: 23,442.
- Matrix sparsity: approximately 99.18%.

### BM25

Probabilistic keyword-based ranking using BM25Okapi.

- k1: 1.5.
- b: 0.75.
- Vocabulary size: 4,422.

### Dense Semantic Retrieval

Transformer-based semantic retrieval using `sentence-transformers/all-MiniLM-L6-v2`.

- Embedding dimensions: 384.
- Maximum model sequence length: 256 tokens.
- Semantic passage window: 240 tokens.
- Passage overlap: 40 tokens.
- Semantic passages: 563.
- Embeddings are normalized.
- FAISS IndexFlatIP performs exact inner-product similarity search.

Semantic passages are mapped back to their original document chunks to preserve citation metadata.

### Hybrid Retrieval

Combines TF-IDF, BM25 and dense retrieval using Reciprocal Rank Fusion.

- RRF constant: 60.
- Candidate retrieval depth: 30.
- Initial retrieval weights: equal across the three methods.

The retrieval methods have not been tuned using the formal evaluation dataset.

## 5. Baseline RAG Pipeline

1. Validate the student question.
2. Retrieve relevant evidence using hybrid retrieval.
3. Construct the evidence context.
4. Generate a structured Gemini response.
5. Parse the JSON response.
6. Validate citations against the original evidence.
7. Return a standardized response.

## 6. Autonomous Agent

The agent extends the baseline pipeline with intelligent request analysis, retrieval method selection, evidence assessment, query reformulation and contextual expansion.

The agent determines whether to retrieve evidence, request clarification or reject unsupported requests.

When evidence is incomplete, the agent can formulate a targeted search query and perform additional retrieval.

Contextual neighbor expansion recovers relevant policy continuations that may be separated by chunk or page boundaries.

Execution limits:

- Maximum retrieval rounds: 3.
- Maximum accumulated evidence chunks: 12.
- Maximum evidence assessment attempts: 3.
- Maximum API attempts per retry-wrapper call: 3.

## 7. Citation Validation

Generated citations are checked against the original retrieved evidence.

Validation includes:

- Valid source identifiers.
- Nonempty supporting excerpts.
- Excerpt existence in the original source.
- Matching inline citations and citation objects.
- Support for individual and grouped inline citations.
- Up to three answer-generation attempts to correct invalid citations.
- Duplicate citation removal.
- Trusted document, page and section metadata.

Citation validation does not independently establish semantic entailment or complete factual correctness.

## 8. API Reliability

The Gemini integration includes bounded retries for temporary API failures, including HTTP 429 rate-limit responses and supported temporary server errors.

Request delays reduce the likelihood of exceeding API rate limits.

API credentials are loaded from the local `.env` file, which must never be committed.

The configured model is `gemini-3.5-flash-lite`.

## 9. Integration Interfaces

### Retrieval

```python
from src.retrieval import retrieve

results = retrieve(
    question="What are the minimum admission requirements?",
    method="hybrid",
    k=5
)
```

Supported methods: `tfidf`, `bm25`, `dense`, `hybrid`.

Each result includes:

- chunk_id
- document
- page
- section
- text
- score

### Baseline RAG

```python
from src.rag import answer_question

result = answer_question(
    "What are the minimum admission requirements?"
)
```

### Agentic RAG

```python
from src.agent import agent_answer_question

result = agent_answer_question(
    "What are the minimum admission requirements?"
)
```

Standard response fields:

- answer
- citations
- status
- tools_used
- response_time_seconds

Additional agent response fields:

- trace
- retrieval_rounds
- evidence_count
- evidence_chunk_ids

Supported response statuses:

- ANSWERED
- INSUFFICIENT_INFORMATION
- CLARIFICATION_REQUIRED
- ERROR

## 10. Automated Testing

Historical standalone core regression test results:

| Metric | Result |
|---|---:|
| Total tests | 18 |
| Passed | 18 |
| Failed | 0 |
| Test duration | 19.00 seconds |

The tests cover retrieval, citation validation, local request protection, evidence assessment validation, assessment retries, controller failure handling, neighbor prioritization and API retry behavior.

The core notebook contains 140 cells, including 108 executed code cells, with no saved execution errors in the reviewed final execution.

## 11. Preliminary Functional Evaluation

Five functional test cases were used to compare baseline and agentic RAG.

| Metric | Baseline RAG | Agentic RAG |
|---|---:|---:|
| Expected status agreement | 80% | 100% |
| Matched expected statuses | 4/5 | 5/5 |
| Average response time | 13.1727 s | 14.3829 s |
| Average citations per question | 0.8 | 0.8 |

The agent improved expected response status agreement by 20 percentage points.

These results represent a small functional evaluation and must not be interpreted as overall answer accuracy.

Measured latency includes API throttling and retry delays.

## 12. Agentic Retrieval Case Study

Question: What are the minimum admission requirements?

The earlier implementation retrieved an incomplete list accounting for only 11 of the 16 required academic units.

The improved agent:

1. Retrieved initial evidence using hybrid retrieval.
2. Identified missing academic requirements.
3. Reformulated the retrieval query.
4. Executed BM25 retrieval.
5. Expanded contextual neighbors.
6. Recovered the missing continuation on page 25.
7. Generated a complete academic unit list.
8. Validated four supporting citations.

Final standalone results:

| Metric | Result |
|---|---|
| Response status | ANSWERED |
| Academic units included | 16/16 |
| Retrieval rounds | 2 |
| Evidence chunks | 12 |
| Validated citations | 4 |
| Response time | 33.8441 seconds |

This case demonstrates the benefit of adaptive retrieval and contextual evidence expansion.

## 13. Environment Setup

Use Python 3.11.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Insert a valid Gemini API key into `.env`. If an existing `.env` already contains a working key, do not overwrite it.

The embedding model may require internet access during its first download.

Run the automated tests:

```powershell
python -m pytest tests/test_core.py -v
```

## 14. Evaluation Engineer Instructions

Use `data/evaluation/questions.csv`.

The dataset contains:

- 40 direct questions.
- 10 scenario-based questions.
- 10 unanswerable questions.

Compare all four retrieval methods using the same answerable questions.

Required retrieval metrics:

- Precision@K.
- Recall@K.
- Mean Reciprocal Rank.
- Hit Rate@K.

Deduplicate retrieved pages while preserving ranking.

Evaluate unanswerable questions separately.

For generation evaluation, compare baseline and agentic RAG using answer correctness, citation accuracy, abstention accuracy and response time.

Report technical errors separately from valid abstentions.

Do not fabricate experimental results or treat mocked responses as live model outputs.

Document the evaluation protocol, metric definitions, API limitations and actual results.

## 15. Streamlit Integration

Use `agent_answer_question()` as the primary answering function.

The application should display:

- Student question input.
- Generated academic answer.
- Response status.
- Supporting citations.
- Document names and page numbers.
- Supporting excerpts.
- Response time.
- Optional expandable agent execution trace.

Handle all four response statuses appropriately.

Do not duplicate the retrieval or generation algorithms inside the application.

Do not expose API credentials or internal exceptions.

Provide a loading indicator because agentic requests may require multiple API calls.

## 16. Known Limitations

- The knowledge base contains selected catalog sections rather than the entire university catalog.
- The source represents the 2025–2026 academic year.
- LLM outputs may vary between executions.
- API quotas and retry delays affect latency.
- Citation validation does not guarantee complete semantic correctness.
- Local prompt injection detection is not comprehensive.
- Successful functional tests do not establish dataset-wide accuracy.
- Q038 remains a citation validation failure in both pipelines.
- AI-assisted answer grades require independent human verification.

## 17. Final Integration Results

| Metric | Result |
|---|---:|
| Full automated test suite | 101 passed |
| Evaluation questions | 60 |
| Generation records | 120 |
| Graded answerable records | 100 |
| Baseline weighted correctness | 91% |
| Agentic weighted correctness | 93% |
| Technical success rate | 98.33% |
| Remaining technical errors | 2 |
| Final notebook execution errors | 0 |

The final evaluation includes checkpoint retries.
Original and corrected first-run results are preserved
for transparent comparison.

The final integrated notebook is:

`notebooks/UniGuide_AI_Final.ipynb`

Run the complete regression suite with:

```powershell
python -m pytest tests/ -v
```

## 18. Remaining Submission Deliverables

- Final repository consolidation.
- Presentation.
- Demonstration video.
- Final submission.
