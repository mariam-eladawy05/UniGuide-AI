# UniGuide AI - Shared Technical Interfaces

## 1. Raw Dataset

Location:

data/raw/UF_Catalog_2025_2026.pdf

## 2. Processed Dataset

Location:

data/processed/chunks.json

The file must contain a JSON array of objects.

Each chunk must contain:

```json
{
    "chunk_id": "UF_1896_001",
    "document": "UF Undergraduate Catalog 2025-2026",
    "academic_year": "2025-2026",
    "page": 1896,
    "section": "Academic Progress Policies",
    "text": "Actual extracted policy text"
}
```

Use original one-based PDF page numbers.
Keep chunks within individual PDF pages.

## 3. Evaluation Dataset

Location:

data/evaluation/questions.csv

Required columns:

question_id,question,reference_answer,relevant_pages,category,answerable

Store relevant_pages as a JSON array.
Store answerable as true or false.

Unanswerable questions must have an empty relevant_pages array.

## 4. Retrieval Interface

Module:

src/retrieval.py

Function:

```python
retrieve(question: str, method: str = "hybrid", k: int = 5) -> list[dict]
```

Supported methods:

- tfidf
- bm25
- dense
- hybrid

Each result must include:

- chunk_id
- document
- page
- section
- text
- score

## 5. RAG Interface

Module:

src/rag.py

Function:

```python
answer_question(question: str) -> dict
```

Expected response:

```json
{
    "answer": "Generated academic answer",
    "citations": [
        {
            "document": "UF Undergraduate Catalog 2025-2026",
            "page": 1896,
            "section": "Academic Progress Policies",
            "excerpt": "Relevant policy excerpt"
        }
    ],
    "status": "ANSWERED",
    "tools_used": [],
    "response_time_seconds": 1.2
}
```

Supported statuses:

- ANSWERED
- INSUFFICIENT_INFORMATION
- CLARIFICATION_REQUIRED
- ERROR

The example values are illustrative, not verified policy statements.

## 6. Evaluation Rules

- Evaluate retrieval relevance at the page level.
- Deduplicate retrieved pages while preserving ranking.
- Use the same evaluation questions across retrieval methods.
- Exclude unanswerable questions from retrieval relevance metrics.
- Evaluate unanswerable questions separately.
- Never fabricate experimental results.
- Label all synthetic tests and mock responses.

## 7. Development Rules

- Develop and test in individual notebooks first.
- Convert tested functions into Python modules.
- Use relative paths rather than personal computer paths.
- Never upload API keys.
- Never overwrite another member's notebook.
- Commit meaningful changes regularly.
- Submit changes through pull requests.
- The lead developer reviews all changes before merging.

## 8. Agentic RAG Interface

Module: `src/agent.py`

```python
from src.agent import agent_answer_question

result = agent_answer_question("What are the minimum admission requirements?")
```

The agent returns all standard RAG response fields, plus:

| Field | Description |
|---|---|
| trace | Ordered agent execution events |
| retrieval_rounds | Number of retrieval rounds performed |
| evidence_count | Number of accumulated evidence chunks |
| evidence_chunk_ids | Original identifiers of accumulated chunks |

Each validated citation also includes `source_id` and `chunk_id`.

The agent supports:

- Local request validation.
- Intelligent request analysis.
- Retrieval method selection.
- Evidence sufficiency assessment.
- Autonomous query reformulation.
- Contextual neighbor expansion.
- Grounded answer generation.
- Citation validation.
- Controlled error handling.

### Execution Constraints

- Maximum retrieval rounds: 3.
- Maximum context chunks: 12.
- Maximum structured evidence assessment attempts: 3.
- Maximum API attempts per retry-wrapper call: 3.

Use `src.rag.answer_question` for baseline RAG and `src.agent.agent_answer_question` for agentic RAG.

The Streamlit application should use the agentic interface as its primary answering pipeline.
