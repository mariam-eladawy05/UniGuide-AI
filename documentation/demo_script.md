# UniGuide AI - Demo Script (Teammate 2)

About 5 minutes. Presenter: Teammate 2 (application and evaluation).

The questions below come from teammate 1's evaluation dataset
(`data/evaluation/questions.csv`). The expected answers are that dataset's
reference answers. Always check the live answer on screen; do not claim a
result the app did not show.

## 0. Before the audience arrives

On a branch that has the lead's `src/` modules (for example after `main` is
merged), from the repository root:

```bash
python -m pytest tests/test_evaluation.py tests/test_app_ui.py -q
python -m streamlit run app.py
```

- `.env` must contain `GEMINI_API_KEY`. Never show the `.env` file on screen.
- Ask one warm-up question before the demo. The first question loads the
  embedding model and can take a minute.
- Keep `results/graphs/` open in another window.

## 1. Introduce the app (30 s)

"UniGuide AI answers questions about selected sections of the University of
Florida 2025-2026 undergraduate catalog. Every answer shows its status, the
catalog pages it used and the excerpts that support it."

Point out the welcome page and its suggested questions, then the chat box.
Each answer shows its status, the answer with numbered source markers,
citation cards (document, page, section; open one to read its excerpt) and
the response statistics: response time, retrieval rounds, evidence chunks and
citations. The sidebar switches between Agentic RAG (default) and Baseline
RAG, starts a new conversation and lists recent conversations.

## 2. Answerable question (1 min)

Ask: **Is Early Action admission binding at UF?** (Q005)

Dataset answer: No, Early Action is a non-binding application option
(page 24).

Show the citation and its page. Open the catalog PDF at that page if time
allows.

## 3. Scenario question (1 min)

Ask: **A transfer applicant has 65 transferable semester credits but an
overall GPA of 1.8. Do they meet the minimum transfer eligibility
requirements?** (Q043)

Dataset answer: No. The credit requirement is met, but the overall GPA is
below the minimum (page 26).

Open "Agent execution timeline" under the answer and explain in one
sentence: the agent checks whether its evidence is enough and can search
again before it answers.

## 4. Unanswerable question (45 s)

Ask: **What grade did I receive in my mathematics course last semester?**
(Q053)

Expected status: `INSUFFICIENT_INFORMATION`, with no invented citation.

Say: "The catalog does not hold personal records, so the right behaviour is
to decline. We measure this separately as abstention accuracy."

## 5. Edge cases (30 s)

- Switch to **Baseline RAG** in the sidebar: earlier answers stay on screen,
  and the next question uses the single hybrid search pipeline.
- Press **New conversation**, then reopen the earlier one from
  **Recent conversations**.
- Without an API key the app shows a clear message instead of crashing.
  There is no demo or mock mode: every answer on screen is a real one.

## 6. Evaluation results (1 min 30 s)

Open the **Evaluation Dashboard** page (or `results/graphs/` in a file
window). Its charts read the files in `results/` when the page opens.

Explain:

- Relevance is judged at the page level. Repeated pages are counted once,
  in rank order.
- Precision@K divides by K. Recall@K divides by the number of relevant
  pages. Hit Rate@K asks whether any relevant page is in the top K. MRR
  rewards finding a relevant page early.
- All four methods (TF-IDF, BM25, dense, hybrid) use the same 50 answerable
  questions at K = 1, 3, 5. The 10 unanswerable questions are scored
  separately.
- Read the best method and its scores from `results/metrics.csv` on the day.
  Do not quote numbers from memory.

If the generation comparison was run, show `results/generation_metrics.csv`:
citation page match, abstention accuracy, technical errors and response
time for baseline vs agentic RAG.

## 7. Limitations (30 s)

- 60 questions in total, so the results are indicative, not definitive.
- Only selected catalog sections are indexed.
- Gemini answers and response times vary between runs and depend on API
  limits.
- Citation page match does not prove the answer is correct; correctness is
  graded by hand against the reference answers.
