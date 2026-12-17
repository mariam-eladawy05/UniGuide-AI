<div align="center">

# UniGuide AI

### Intelligent University Regulations & Academic Advisor

![Python](https://img.shields.io/badge/Python-3.11-blue)
![NLP](https://img.shields.io/badge/NLP-Transformers-purple)
![RAG](https://img.shields.io/badge/Architecture-RAG-orange)
![FAISS](https://img.shields.io/badge/Search-FAISS-green)
![Gemini](https://img.shields.io/badge/LLM-Google%20Gemini-blue)
![Streamlit](https://img.shields.io/badge/Interface-Streamlit-red)
![Status](https://img.shields.io/badge/Status-Implementation%20Complete-green)

**Natural Language Processing - Final Project 2026**

</div>

---

## Project Overview

UniGuide AI is an intelligent academic advisor designed to help
students understand university regulations through natural language
questions.

The system uses Retrieval-Augmented Generation (RAG) to retrieve
relevant academic policies and generate grounded answers with
document and page citations.

## Final Project Submission

| Deliverable | File |
|---|---|
| Final Presentation | [PowerPoint Presentation](submission/UniGuide_AI_Presentation.pptx) |
| Demonstration Video | [Project Demo](submission/UniGuide_AI_Demo.mp4) |
| Final Integrated Notebook | [Jupyter Notebook](notebooks/UniGuide_AI_Final.ipynb) |
| Source Code | [Implementation](src/) |
| Evaluation Results | [Experimental Results](results/) |
| Technical Documentation | [Documentation](documentation/) |
| Automated Tests | [Test Suite](tests/) |

## Problem Statement

University regulations are often distributed across lengthy documents,
making it difficult for students to find accurate academic information.

UniGuide AI aims to simplify this process by providing an intelligent,
searchable, and citation-based academic assistant.

## Project Objectives

- Extract and preprocess real university regulations.
- Compare traditional and semantic retrieval techniques.
- Implement Transformer-based text embeddings.
- Build a hybrid retrieval system.
- Generate grounded answers using RAG.
- Provide verifiable source citations.
- Implement Agentic AI capabilities.
- Evaluate retrieval and answer quality.
- Deliver a user-friendly academic advisor interface.

## System Architecture

```mermaid
flowchart TD
    A[Official University Catalog] --> B[PDF Extraction]
    B --> C[Text Cleaning and Chunking]
    C --> D[Processed Knowledge Base]

    D --> E[TF-IDF]
    D --> F[BM25]
    D --> G[Transformer Embeddings]
    G --> H[FAISS Vector Search]

    E --> I[Hybrid Retrieval]
    F --> I
    H --> I

    J[Student Question] --> K[Academic AI Agent]
    K --> I

    I --> M[Evidence Assessment]
    M -->|Incomplete evidence| R[Query Reformulation and Neighbor Expansion]
    R --> I
    M -->|Sufficient evidence| N[Gemini RAG Pipeline]
    N --> O[Citation Verification]
    O --> P[Answer with Sources]

    P --> Q[Streamlit Interface]
```

## NLP Techniques

| Technique | Purpose |
|---|---|
| Text Preprocessing | Clean extracted policy text |
| Text Chunking | Divide documents into searchable passages |
| TF-IDF | Traditional retrieval baseline |
| BM25 | Keyword-based retrieval |
| Transformer Embeddings | Semantic text representation |
| FAISS | Efficient vector similarity search |
| Hybrid Retrieval | Combine lexical and semantic retrieval |
| RAG | Generate grounded academic answers |
| Agentic AI | Select tools and perform multi-step tasks |

## Dataset

| Property | Description |
|---|---|
| University | University of Florida |
| Source | Undergraduate Catalog |
| Academic Year | 2025-2026 |
| Original Format | PDF |
| Original Pages | 2,589 |
| File Size | Approximately 24.51 MB |
| Language | English |

The knowledge base contains 112 selected pages, 299 chunks and 563 semantic passages. It focuses on academic regulations,
admission, advising, graduation, registration, examinations,
academic standing and university deadlines.

Official catalog: https://catalog.ufl.edu/

The system is based on the 2025-2026 catalog and should not be
considered an official source of current university regulations.

## Team Responsibilities

| Role | Responsibilities | Branch |
|---|---|---|
| Lead NLP and AI Engineer | Retrieval, embeddings, RAG, Agentic AI, integration and revision | core-nlp-rag |
| Data Preparation Engineer | PDF extraction, cleaning, chunking and evaluation dataset | data-preparation |
| Evaluation and Application Engineer | Evaluation metrics, Streamlit, testing and visualization | evaluation-app |

## Development Timeline

```mermaid
gantt
    title UniGuide AI - Development Schedule
    dateFormat YYYY-MM-DD
    axisFormat %d Dec

    section Phase 1
    Data Preparation           :2026-12-10, 2d
    Retrieval Development      :2026-12-10, 2d
    UI and Metric Development  :2026-12-10, 2d

    section Phase 2
    Evaluation Dataset         :2026-12-12, 2d
    RAG and Agentic AI          :2026-12-12, 2d
    Evaluation and Integration :2026-12-12, 2d

    section Phase 3
    Final Revision             :2026-12-14, 1d
    Testing and Documentation  :2026-12-14, 1d

    section Preparation
    Team Study and Revision    :2026-12-15, 4d
    Final Submission           :milestone, 2026-12-19, 0d
```

## Repository Structure

```text
UniGuide-AI/
|-- data/
|   |-- raw/
|   |-- processed/
|   `-- evaluation/
|-- notebooks/
|   |-- 01_Data_Preparation.ipynb
|   |-- 02_Core_NLP_and_RAG.ipynb
|   |-- 03_Evaluation_and_App.ipynb
|   `-- UniGuide_AI_Final.ipynb
|-- src/
|-- results/
|   |-- graphs/
|   |-- original_evaluation/
|   `-- corrected_first_run/
|-- tests/
|-- documentation/
|-- scripts/
|-- uniguide_ui/
|-- submission/
|   |-- UniGuide_AI_Presentation.pptx
|   `-- UniGuide_AI_Demo.mp4
|-- app.py
|-- requirements.txt
|-- .env.example
|-- .gitignore
`-- README.md
```

## Getting Started

### Clone the Repository

```bash
git clone https://github.com/mariam-eladawy05/UniGuide-AI.git
cd UniGuide-AI
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Configure Gemini

Copy `.env.example` to `.env` and insert your own Gemini API key.

Never commit API keys or credentials to GitHub.

### Open the Notebooks

```bash
jupyter notebook
```

### Run the Application

```bash
python -m streamlit run app.py
```

The app has four pages: the AI Academic Advisor chat (Agentic RAG or
Baseline RAG), the Evaluation Dashboard (read from the files in `results/`),
System Architecture and About. Chat history is saved locally in
`.uniguide_history/`, which git ignores. The first question loads the
embedding model, so it can take a minute.

## Evaluation Methodology

The completed evaluation compares TF-IDF, BM25, dense retrieval
and hybrid retrieval using:

- Precision@K
- Recall@K
- Mean Reciprocal Rank
- Hit Rate@K
- Answer Correctness
- Citation Accuracy
- Abstention Accuracy
- Response Time

### Final Retrieval Results

| Method | Precision@5 | Recall@5 | Hit@5 | MRR@5 |
|---|---:|---:|---:|---:|
| TF-IDF | 21.2% | 97% | 98% | 0.906 |
| BM25 | 20.8% | 96% | 98% | 0.892 |
| Dense | 17.2% | 81% | 82% | 0.720 |
| Hybrid RRF | 20% | 94% | 94% | 0.872 |

### Final Generation Results

The evaluation contains 60 questions: 40 direct,
10 scenario-based and 10 unanswerable questions.
Both pipelines were evaluated, producing 120 records.

| Metric | Baseline RAG | Agentic RAG |
|---|---:|---:|
| Weighted answer correctness | 91% | 93% |
| Citation page match | 97.87% | 100% |
| Answerable response rate | 94% | 96% |
| Strict abstention accuracy | 90% | 60% |
| Combined decline or clarification rate | 90% | 100% |
| End-to-end weighted accuracy | 90.83% | 87.50% |
| Technical success rate | 98.33% | 98.33% |
| Average response time | 11.64 s | 28.46 s |

Correctness uses AI-assisted reference-answer grading
with scores of 0, 0.5 and 1. Human verification is recommended.
Citation page matching does not establish semantic entailment.

The original evaluation recorded 19 technical errors.
The corrected first run recorded four errors.
After bounded checkpoint retries, two errors remained.

The agent improves answer coverage and combined
decline behavior, but requires more API calls and latency.

![Generation comparison](results/graphs/generation_comparison.png)

### Verification

- 101 automated tests passed.
- Final integrated notebook executed locally.
- 299 processed chunks and 563 semantic passages.
- 384-dimensional semantic embeddings.
- All 120 generation records preserved.
- All 100 answerable-question grades matched by fingerprint.

### Limitations

- Historical 2025-2026 catalog with 112 selected pages.
- Generated answers may vary between runs.
- API availability and throttling affect latency.
- Citation validation does not guarantee factual completeness.
- Prompt injection protection is not comprehensive.
- Q038 failed in both pipelines because generated excerpts
  did not exactly match retrieved evidence.
- Generation evaluation uses saved real API responses.
- The final results include bounded checkpoint retries.


## Development Progress

- [x] Project idea selected
- [x] Official dataset obtained
- [x] Repository initialized
- [x] Team roles assigned
- [x] Development environment prepared
- [x] Data preprocessing
- [x] Evaluation dataset
- [x] TF-IDF retrieval
- [x] BM25 retrieval
- [x] Transformer embeddings
- [x] FAISS vector search
- [x] Hybrid retrieval
- [x] Gemini integration
- [x] RAG pipeline
- [x] Citation verification
- [x] Agentic AI
- [x] Streamlit interface
- [x] Performance evaluation
- [x] Final integrated notebook
- [x] Automated testing
- [x] Final presentation
- [x] Demonstration video
- [x] Final submission

## Git Workflow

Development was performed on separate team branches. The final implementation is consolidated after integration and regression testing.

Changes must be reviewed and tested before merging into main.

Do not push unfinished code directly to main.

## Disclaimer

UniGuide AI is an educational university project.
It is not affiliated with the University of Florida and does not
replace official academic advising.

---

<div align="center">

**UniGuide AI | NLP Final Project | 2026**

Making university regulations easier to understand.

</div>
