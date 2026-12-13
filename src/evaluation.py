"""
UniGuide AI - retrieval and response-time evaluation (Teammate 2).

What this module does
---------------------
It scores how well a retrieval method finds the right catalog PAGES for a
question. Everything is measured at the page level:

* Precision@K  = (relevant pages among the top K unique pages) / K
                 The denominator is always K, even if fewer than K unique
                 pages were retrieved. Missing slots count as misses.
* Recall@K     = (relevant pages among the top K unique pages)
                 / (number of relevant pages for the question)
* Hit Rate@K   = 1 if at least one relevant page is in the top K, else 0
* MRR          = mean of 1 / (rank of the first relevant page).
                 A question with no relevant page in the list scores 0.
* Response time = wall-clock seconds for one call, measured with
                 time.perf_counter().

Rules we follow
---------------
1. Pages are de-duplicated in rank order before scoring. If a method returns
   chunks from pages [4, 4, 7], the ranked page list is [4, 7].
2. Unanswerable questions (an empty relevant_pages list) are EXCLUDED from
   the retrieval metrics, because there is no correct page to find. They are
   scored separately with abstention_accuracy().
3. retrieve() returns CHUNKS, and several chunks can come from one page. To
   score "up to K unique pages" fairly, we ask retrieve() for more chunks
   than K (CANDIDATE_K, default 20), de-duplicate the pages, then cut to K.
4. This file never invents numbers. Real results come only from running the
   lead's src/retrieval.py, src/rag.py and src/agent.py on
   data/evaluation/questions.csv (see documentation/TECHNICAL_INTERFACES.md).

The metric functions are pure Python with no third-party imports, so the
tests run anywhere. pandas and matplotlib are only imported inside the
functions that need them.
"""

from __future__ import annotations

import json
import time
from typing import Any, Callable, Iterable, Sequence

# --------------------------------------------------------------------------
# 1. Small helpers
# --------------------------------------------------------------------------


def dedupe_pages(pages: Iterable[Any]) -> list:
    """Remove repeated pages but keep the first-seen (best) rank order.

    >>> dedupe_pages([4, 4, 7, 2, 7])
    [4, 7, 2]
    """
    seen = set()
    unique = []
    for page in pages:
        if page not in seen:
            seen.add(page)
            unique.append(page)
    return unique


def top_k_unique(pages: Iterable[Any], k: int) -> list:
    """Return at most k unique pages, in rank order."""
    if k <= 0:
        raise ValueError("k must be a positive integer")
    return dedupe_pages(pages)[:k]


def parse_relevant_pages(value: Any) -> list[int]:
    """Turn the relevant_pages cell from the CSV into a list of ints.

    The CSV stores it as JSON text, e.g. "[12, 13]" or "[]".
    An empty list means the question is unanswerable from the catalog.
    """
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [int(p) for p in value]
    text = str(value).strip()
    if text == "" or text.lower() == "nan":
        return []
    parsed = json.loads(text)
    if isinstance(parsed, (int, float)):
        parsed = [parsed]
    return [int(p) for p in parsed]


def is_answerable(relevant_pages: Sequence[Any]) -> bool:
    """A question is answerable if it has at least one relevant page."""
    return len(relevant_pages) > 0


def extract_pages(results: Any) -> list:
    """Pull page numbers out of whatever retrieve() returns.

    Accepts the shapes we are likely to see, so this file does not depend on
    one exact format:
      * a list of ints:                       [12, 4, 12]
      * a list of dicts with "page" or "page_number"
      * a list of objects with a .page or .page_number attribute
      * a dict with a "results" or "chunks" list of any of the above
    The agreed format (TECHNICAL_INTERFACES.md section 4) is a list of dicts
    with chunk_id, document, page, section, text and score.
    """
    if isinstance(results, dict):
        for key in ("results", "chunks", "documents"):
            if key in results:
                results = results[key]
                break
    pages = []
    for item in results or []:
        if isinstance(item, (int, str)):
            pages.append(int(item))
        elif isinstance(item, dict):
            page = item.get("page", item.get("page_number"))
            if page is not None:
                pages.append(int(page))
        else:
            page = getattr(item, "page", getattr(item, "page_number", None))
            if page is not None:
                pages.append(int(page))
    return pages


# --------------------------------------------------------------------------
# 2. The metrics (one question at a time)
# --------------------------------------------------------------------------


def _hits(retrieved: Iterable[Any], relevant: Iterable[Any], k: int) -> int:
    """How many of the top k unique retrieved pages are relevant."""
    relevant_set = set(relevant)
    return sum(1 for page in top_k_unique(retrieved, k) if page in relevant_set)


def precision_at_k(retrieved, relevant, k: int) -> float:
    """Relevant pages in the top k unique pages, divided by k (always k)."""
    return _hits(retrieved, relevant, k) / k


def recall_at_k(retrieved, relevant, k: int) -> float:
    """Relevant pages in the top k unique pages, divided by all relevant pages."""
    relevant = dedupe_pages(relevant)
    if not relevant:
        raise ValueError("recall is undefined for an unanswerable question")
    return _hits(retrieved, relevant, k) / len(relevant)


def hit_rate_at_k(retrieved, relevant, k: int) -> float:
    """1.0 if any relevant page is in the top k unique pages, else 0.0."""
    return 1.0 if _hits(retrieved, relevant, k) > 0 else 0.0


def reciprocal_rank(retrieved, relevant, k: int | None = None) -> float:
    """1 / rank of the first relevant page (ranks start at 1), else 0.

    If k is given, only the top k unique pages are looked at (MRR@K).
    """
    relevant_set = set(relevant)
    pages = dedupe_pages(retrieved) if k is None else top_k_unique(retrieved, k)
    for rank, page in enumerate(pages, start=1):
        if page in relevant_set:
            return 1.0 / rank
    return 0.0


def mean(values: Sequence[float]) -> float:
    """Average of a list; raises on an empty list so we never report 0 by accident."""
    if len(values) == 0:
        raise ValueError("cannot average an empty list")
    return sum(values) / len(values)


def mean_reciprocal_rank(runs: Sequence[tuple], k: int | None = None) -> float:
    """MRR over many questions. runs = [(retrieved_pages, relevant_pages), ...]."""
    return mean([reciprocal_rank(r, rel, k) for r, rel in runs])


def abstention_accuracy(abstained: Sequence[bool]) -> float:
    """Share of unanswerable questions where the system correctly declined.

    Pass one True/False per unanswerable question: True if the system
    abstained (said the catalog does not answer it), False if it answered.
    """
    return mean([1.0 if flag else 0.0 for flag in abstained])


# --------------------------------------------------------------------------
# 3. Timing
# --------------------------------------------------------------------------


def timed_call(func: Callable, *args, **kwargs) -> tuple[Any, float]:
    """Run func and return (its result, seconds it took)."""
    start = time.perf_counter()
    result = func(*args, **kwargs)
    return result, time.perf_counter() - start


# --------------------------------------------------------------------------
# 4. Loading the evaluation questions
# --------------------------------------------------------------------------

DEFAULT_METHODS = ("tfidf", "bm25", "dense", "hybrid")
DEFAULT_KS = (1, 3, 5)
CANDIDATE_K = 20  # chunks requested per question before page de-duplication

# Statuses defined in TECHNICAL_INTERFACES.md section 5.
STATUS_ANSWERED = "ANSWERED"
STATUS_INSUFFICIENT = "INSUFFICIENT_INFORMATION"  # a valid abstention
STATUS_CLARIFICATION = "CLARIFICATION_REQUIRED"
STATUS_ERROR = "ERROR"  # a technical failure, never counted as an abstention


def parse_answerable(value: Any) -> bool:
    """Read the answerable column, stored as true or false."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "1", "yes"):
        return True
    if text in ("false", "0", "no"):
        return False
    raise ValueError(f"answerable must be true or false, got {value!r}")


def load_questions(csv_path: str = "data/evaluation/questions.csv"):
    """Read the evaluation CSV and add parsed columns.

    Adds relevant_pages_list (list of ints) and answerable_flag (bool).
    Stops with an error if a row says answerable but has no pages, or the
    other way round, so a data mistake never turns into a wrong score.
    """
    import pandas as pd

    df = pd.read_csv(csv_path)
    required = {"question_id", "question", "reference_answer",
                "relevant_pages", "category", "answerable"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"{csv_path} is missing columns: {sorted(missing)}")

    df["relevant_pages_list"] = df["relevant_pages"].apply(parse_relevant_pages)
    df["answerable_flag"] = df["answerable"].apply(parse_answerable)

    mismatched = df[df["answerable_flag"] != df["relevant_pages_list"].apply(is_answerable)]
    if not mismatched.empty:
        raise ValueError("answerable does not match relevant_pages for: "
                         + ", ".join(mismatched["question_id"].astype(str)))
    return df


# --------------------------------------------------------------------------
# 5. Retrieval comparison (uses the lead's retrieve function)
# --------------------------------------------------------------------------


def evaluate_retrieval(questions_df, retrieve_fn: Callable,
                       methods: Sequence[str] = DEFAULT_METHODS,
                       ks: Sequence[int] = DEFAULT_KS,
                       candidate_k: int = CANDIDATE_K):
    """Score every method on the SAME answerable questions.

    retrieve_fn is retrieve(question, method, k) from src/retrieval.py.
    For each question and method we call it ONCE with k=candidate_k, time
    that call, and score every K from the same ranked list.

    Returns (summary_df, per_question_df). summary_df has one row per method
    and K with mean Precision@K, Recall@K, Hit Rate@K, MRR@K and seconds.
    """
    import pandas as pd

    answerable = questions_df[questions_df["answerable_flag"]]
    if answerable.empty:
        raise ValueError("no answerable questions to evaluate")
    if candidate_k < max(ks):
        raise ValueError("candidate_k must be at least the largest K")

    rows = []
    for method in methods:
        for _, q in answerable.iterrows():
            relevant = q["relevant_pages_list"]
            try:
                results, seconds = timed_call(retrieve_fn, q["question"], method, candidate_k)
                retrieved = extract_pages(results)
                error = ""
            except Exception as exc:  # record failures instead of hiding them
                retrieved, seconds, error = [], float("nan"), type(exc).__name__
            for k in ks:
                rows.append({
                    "method": method,
                    "k": k,
                    "question_id": q["question_id"],
                    "category": q["category"],
                    "precision": precision_at_k(retrieved, relevant, k),
                    "recall": recall_at_k(retrieved, relevant, k),
                    "hit_rate": hit_rate_at_k(retrieved, relevant, k),
                    "reciprocal_rank": reciprocal_rank(retrieved, relevant, k),
                    "seconds": seconds,
                    "error": error,
                })

    per_question = pd.DataFrame(rows)
    summary = (
        per_question.groupby(["method", "k"], sort=False)
        .agg(precision_at_k=("precision", "mean"),
             recall_at_k=("recall", "mean"),
             hit_rate_at_k=("hit_rate", "mean"),
             mrr_at_k=("reciprocal_rank", "mean"),
             mean_seconds=("seconds", "mean"),
             n_questions=("question_id", "count"),
             n_errors=("error", lambda e: int((e != "").sum())))
        .reset_index()
    )
    return summary, per_question


# --------------------------------------------------------------------------
# 6. Generation comparison (baseline RAG vs agent; needs a Gemini API key)
# --------------------------------------------------------------------------


def cited_pages(response: dict) -> list[int]:
    """Page numbers of the citations in an answer_question() response."""
    pages = []
    for citation in response.get("citations") or []:
        page = citation.get("page") if isinstance(citation, dict) else None
        if page is not None:
            pages.append(int(page))
    return dedupe_pages(pages)


def evaluate_generation(questions_df, answer_fn: Callable, pipeline: str,
                        pause_seconds: float = 0.0):
    """Run answer_fn on every question and record what can be checked automatically.

    answer_fn is src.rag.answer_question or src.agent.agent_answer_question.
    Recorded per question:
      * status and response_time_seconds (from the pipeline itself)
      * citation_page_match: for answerable questions that were answered,
        True if at least one cited page is a relevant page. This is our
        automatic citation-accuracy check against the dataset's pages.
      * abstained_correctly: for unanswerable questions, True if the status
        is INSUFFICIENT_INFORMATION. ERROR is a technical failure and is
        reported separately, never as an abstention.
      * answer_correct: left EMPTY. Grade it by hand against
        reference_answer (1 = correct, 0.5 = partly, 0 = wrong).
    """
    import pandas as pd

    rows = []
    for _, q in questions_df.iterrows():
        try:
            response, wall_seconds = timed_call(answer_fn, q["question"])
            status = response.get("status", STATUS_ERROR)
            answer = response.get("answer", "")
            seconds = response.get("response_time_seconds", wall_seconds)
            pages = cited_pages(response)
        except Exception as exc:
            status, answer, seconds, pages = STATUS_ERROR, f"[{type(exc).__name__}]", float("nan"), []

        relevant = set(q["relevant_pages_list"])
        answerable = bool(q["answerable_flag"])
        rows.append({
            "pipeline": pipeline,
            "question_id": q["question_id"],
            "category": q["category"],
            "answerable": answerable,
            "question": q["question"],
            "reference_answer": q["reference_answer"],
            "answer": answer,
            "status": status,
            "cited_pages": json.dumps(pages),
            "citation_page_match": (bool(relevant & set(pages))
                                    if answerable and status == STATUS_ANSWERED else None),
            "abstained_correctly": (status == STATUS_INSUFFICIENT
                                    if not answerable and status != STATUS_ERROR else None),
            "technical_error": status == STATUS_ERROR,
            "response_time_seconds": seconds,
            "answer_correct": None,
        })
        if pause_seconds:
            time.sleep(pause_seconds)  # be gentle with API rate limits
    return pd.DataFrame(rows)


def summarize_generation(results_df):
    """One row per pipeline. Rates ignore rows that do not apply (None)."""
    import pandas as pd

    def rate(series):
        valid = series.dropna()
        return float(valid.astype(float).mean()) if len(valid) else float("nan")

    rows = []
    for pipeline, g in results_df.groupby("pipeline", sort=False):
        answerable = g[g["answerable"]]
        unanswerable = g[~g["answerable"]]
        rows.append({
            "pipeline": pipeline,
            "n_questions": len(g),
            "answered_rate_on_answerable": rate(answerable["status"] == STATUS_ANSWERED),
            "citation_page_match": rate(answerable["citation_page_match"]),
            "abstention_accuracy": rate(unanswerable["abstained_correctly"]),
            "technical_errors": int(g["technical_error"].sum()),
            "answer_correctness_hand_graded": rate(g["answer_correct"]),
            "mean_response_seconds": float(g["response_time_seconds"].mean()),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 7. Graphs (only ever drawn from REAL results)
# --------------------------------------------------------------------------


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")  # no window needed, works in notebooks and scripts
    import matplotlib.pyplot as plt
    return plt


def save_retrieval_graph(summary_df, path: str = "results/graphs/retrieval_comparison.png") -> str:
    """Four panels (Precision, Recall, Hit Rate, MRR); one line per method over K."""
    import os
    plt = _pyplot()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    metrics = [("precision_at_k", "Precision@K"), ("recall_at_k", "Recall@K"),
               ("hit_rate_at_k", "Hit Rate@K"), ("mrr_at_k", "MRR@K")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for ax, (column, title) in zip(axes.flat, metrics):
        for method, g in summary_df.groupby("method", sort=False):
            ax.plot(g["k"], g[column], marker="o", label=method)
        ax.set_title(title)
        ax.set_ylim(0, 1)
        ax.set_xticks(sorted(summary_df["k"].unique()))
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("K (unique pages)")
    axes[0][0].legend(title="Method")
    n = int(summary_df["n_questions"].iloc[0])
    fig.suptitle(f"Page-level retrieval comparison ({n} answerable questions)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def save_response_time_graph(retrieval_summary, generation_summary=None,
                             path: str = "results/graphs/response_time_comparison.png") -> str:
    """Mean seconds per question for each retrieval method and, if run, each RAG pipeline."""
    import os
    plt = _pyplot()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    panels = 2 if generation_summary is not None and len(generation_summary) else 1
    fig, axes = plt.subplots(1, panels, figsize=(5 * panels + 1, 4.5), squeeze=False)

    times = retrieval_summary.groupby("method", sort=False)["mean_seconds"].first()
    ax = axes[0][0]
    ax.bar(times.index, times.values, color="tab:blue")
    ax.set_title("Retrieval (one call per question)")
    ax.set_ylabel("Mean seconds per question")

    if panels == 2:
        ax = axes[0][1]
        ax.bar(generation_summary["pipeline"], generation_summary["mean_response_seconds"],
               color="tab:orange")
        ax.set_title("Answer generation")
        ax.set_ylabel("Mean seconds per question")

    fig.suptitle("Response time comparison")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
