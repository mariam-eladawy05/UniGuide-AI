"""
UniGuide AI - retrieval, generation and response-time evaluation (Teammate 2).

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

Section 6 scores the two answering pipelines (baseline and agentic RAG) and
can save after every question so an API interruption loses nothing. The
long real run is scripts/run_generation_eval.py.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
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
                    "relevant_pages": json.dumps(list(relevant)),
                    "retrieved_pages": json.dumps(top_k_unique(retrieved, k)),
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
# 6. Generation comparison (baseline RAG vs agentic RAG; needs a Gemini key)
# --------------------------------------------------------------------------
#
# How a generated answer is scored
#   * citation_page_match: answerable question, status ANSWERED, and at least
#     one cited page is a relevant page from questions.csv.
#   * citation_page_precision: share of the cited pages that are relevant.
#   * abstained_correctly: unanswerable question and status
#     INSUFFICIENT_INFORMATION. ERROR rows are left empty, never counted.
#   * false_abstention: answerable question but the pipeline declined
#     (INSUFFICIENT_INFORMATION or CLARIFICATION_REQUIRED).
#   * technical_error: status ERROR. error_kind says why: api_quota (HTTP 429),
#     api_server (5xx), api_other, or pipeline (parsing or citation checks).
#   * token_f1: word overlap between the answer and reference_answer. It is a
#     rough, automatic signal, NOT a correctness grade.
#   * answer_correct: graded against reference_answer (1, 0.5 or 0) and kept
#     in results/answer_grades.csv, matched to the exact answer text by
#     answer_fingerprint so a grade never carries over to a different answer.

GENERATION_PIPELINES = {
    "baseline": ("src.rag", "answer_question"),
    "agentic": ("src.agent", "agent_answer_question"),
}

# src/rag.generate_content_with_retry sleeps this long before EVERY Gemini
# call (both pipelines use it). We report response time with and without it.
BUILTIN_PAUSE_SECONDS = 5.0

RETRYABLE_ERROR_KINDS = ("api_quota", "api_server", "api_other")
DECLINE_STATUSES = (STATUS_INSUFFICIENT, STATUS_CLARIFICATION)

GENERATION_COLUMNS = [
    "pipeline", "question_id", "category", "answerable", "question",
    "reference_answer", "status", "answer", "answer_fingerprint",
    "relevant_pages", "cited_pages", "cited_chunk_ids",
    "citation_page_match", "citation_page_precision", "abstained_correctly",
    "false_abstention", "technical_error", "error_kind", "api_calls",
    "api_error_codes", "response_time_seconds", "wall_seconds",
    "seconds_excluding_builtin_pauses", "retrieval_rounds", "evidence_count",
    "evidence_chunk_ids", "tools_used", "agent_actions", "token_f1", "run_at",
]
GRADE_COLUMNS = ["pipeline", "question_id", "answer_fingerprint",
                 "answer_correct", "grading_note", "grader"]
GRADE_RESULT_COLUMNS = ["answer_correct", "grading_note", "grader"]

_STOPWORDS = frozenset(
    "a an the of to in on at for and or is are was were be been being it its "
    "this that these those by with as from your you can may must will would "
    "should do does did not no if than then there their they them which who "
    "what when where how".split())


def cited_pages(response: dict) -> list[int]:
    """Page numbers of the citations in a pipeline response, in order, no repeats."""
    pages = []
    for citation in response.get("citations") or []:
        page = citation.get("page") if isinstance(citation, dict) else None
        if page is not None:
            pages.append(int(page))
    return dedupe_pages(pages)


def cited_chunk_ids(response: dict) -> list:
    return dedupe_pages(c.get("chunk_id") for c in response.get("citations") or []
                        if isinstance(c, dict) and c.get("chunk_id") is not None)


def answer_fingerprint(answer: Any) -> str:
    """Short hash of the answer text, used to tie a grade to one exact answer."""
    return hashlib.sha1(str(answer or "").encode("utf-8")).hexdigest()[:12]


def _content_tokens(text: Any) -> list[str]:
    text = re.sub(r"\[S\d+\]", " ", str(text or ""), flags=re.I).lower()  # drop [S1] markers
    return [t for t in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text) if t not in _STOPWORDS]


def token_f1(prediction: Any, reference: Any) -> float:
    """Word-overlap F1 (SQuAD style) after removing common words."""
    pred, ref = _content_tokens(prediction), _content_tokens(reference)
    if not pred or not ref:
        return 0.0
    remaining = list(ref)
    common = 0
    for token in pred:
        if token in remaining:
            remaining.remove(token)
            common += 1
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


def classify_error(status: str, api_error_codes: Sequence[Any] = ()) -> str:
    """Why a row is an ERROR ('' when it is not one)."""
    if status != STATUS_ERROR:
        return ""
    codes = list(api_error_codes)
    if 429 in codes:
        return "api_quota"
    if any(isinstance(c, int) and c >= 500 for c in codes):
        return "api_server"
    if codes:
        return "api_other"
    return "pipeline"


class GeminiCallCounter:
    """Counts Gemini calls and records API error codes, per question.

    It wraps client.models.generate_content on the lead's cached client
    (src.rag.get_gemini_client()). The lead's code is not changed; both
    pipelines go through that one client, so every call is seen.
    """

    def __init__(self):
        self.calls = 0
        self.error_codes: list = []

    def reset(self):
        self.calls = 0
        self.error_codes = []

    def wrap(self, client):
        models = client.models
        if getattr(models, "_uniguide_counter", None) is not None:
            models._uniguide_counter = self
            return self
        original = models.generate_content
        counter_holder = models

        def counted_generate_content(*args, **kwargs):
            counter = counter_holder._uniguide_counter
            counter.calls += 1
            try:
                return original(*args, **kwargs)
            except Exception as exc:
                code = getattr(exc, "code", None)
                counter.error_codes.append(code if isinstance(code, int) else type(exc).__name__)
                raise

        models._uniguide_counter = self
        models.generate_content = counted_generate_content
        return self


def generation_row(q, response: dict, wall_seconds: float, pipeline: str,
                   api_calls: int | None = None, api_error_codes: Sequence[Any] = ()) -> dict:
    """Score one pipeline response for one question (see the notes above)."""
    status = response.get("status", STATUS_ERROR)
    answer = response.get("answer", "")
    seconds = response.get("response_time_seconds", wall_seconds)
    pages = cited_pages(response)
    relevant = list(q["relevant_pages_list"])
    answerable = bool(q["answerable_flag"])
    answered = answerable and status == STATUS_ANSWERED
    trace = response.get("trace") or []

    return {
        "pipeline": pipeline,
        "question_id": q["question_id"],
        "category": q["category"],
        "answerable": answerable,
        "question": q["question"],
        "reference_answer": q["reference_answer"],
        "status": status,
        "answer": answer,
        "answer_fingerprint": answer_fingerprint(answer),
        "relevant_pages": json.dumps(relevant),
        "cited_pages": json.dumps(pages),
        "cited_chunk_ids": json.dumps(cited_chunk_ids(response)),
        "citation_page_match": bool(set(relevant) & set(pages)) if answered else None,
        "citation_page_precision": (sum(p in relevant for p in pages) / len(pages)
                                    if answered and pages else None),
        "abstained_correctly": (status == STATUS_INSUFFICIENT
                                if not answerable and status != STATUS_ERROR else None),
        "false_abstention": status in DECLINE_STATUSES if answerable else None,
        "technical_error": status == STATUS_ERROR,
        "error_kind": classify_error(status, api_error_codes),
        "api_calls": api_calls,
        "api_error_codes": json.dumps(list(api_error_codes)),
        "response_time_seconds": seconds,
        "wall_seconds": wall_seconds,
        "seconds_excluding_builtin_pauses": (
            max(0.0, float(seconds) - BUILTIN_PAUSE_SECONDS * api_calls)
            if api_calls is not None and seconds == seconds else None),
        "retrieval_rounds": response.get("retrieval_rounds"),
        "evidence_count": response.get("evidence_count"),
        "evidence_chunk_ids": json.dumps(response.get("evidence_chunk_ids") or []),
        "tools_used": json.dumps(response.get("tools_used") or []),
        "agent_actions": json.dumps([t.get("action") for t in trace if isinstance(t, dict)]),
        "token_f1": token_f1(answer, q["reference_answer"]) if answered else None,
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _call_pipeline(answer_fn: Callable, question: str, counter: GeminiCallCounter | None):
    if counter is not None:
        counter.reset()
    try:
        response, wall = timed_call(answer_fn, question)
    except Exception as exc:  # the lead's functions should not raise, but never hide it
        response, wall = {"answer": f"[{type(exc).__name__}]", "status": STATUS_ERROR}, float("nan")
    if counter is None:
        return response, wall, None, []
    return response, wall, counter.calls, list(counter.error_codes)


def evaluate_generation(questions_df, answer_fn: Callable, pipeline: str,
                        pause_seconds: float = 0.0, counter: GeminiCallCounter | None = None):
    """Run answer_fn on every question in memory (no checkpoint file)."""
    import pandas as pd

    rows = []
    for _, q in questions_df.iterrows():
        response, wall, calls, codes = _call_pipeline(answer_fn, q["question"], counter)
        rows.append(generation_row(q, response, wall, pipeline, calls, codes))
        if pause_seconds:
            time.sleep(pause_seconds)
    df = pd.DataFrame(rows, columns=GENERATION_COLUMNS)
    df["answer_correct"] = None  # graded later against reference_answer
    return df


def _atomic_write_csv(df, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)  # a crash mid-write never leaves a half-written file


def _as_bool_or_none(value):
    if value is None or (isinstance(value, float) and value != value):
        return None
    if isinstance(value, str):
        if value.strip() == "":
            return None
        return value.strip().lower() == "true"
    return bool(value)


def load_generation_results(path: str = "results/generation_results.csv"):
    """Read a generation results file and restore True/False/empty columns."""
    import pandas as pd

    df = pd.read_csv(path, keep_default_na=True)
    for column in ("answerable", "citation_page_match", "abstained_correctly",
                   "false_abstention", "technical_error"):
        if column in df:
            df[column] = df[column].map(_as_bool_or_none).astype(object)
    if "error_kind" in df.columns:
        df["error_kind"] = df["error_kind"].astype("string").fillna("")
    else:
        df["error_kind"] = ""
    return df


def run_generation_with_checkpoint(questions_df, answer_fn: Callable, pipeline: str,
                                   checkpoint_path: str = "results/generation_results.csv",
                                   counter: GeminiCallCounter | None = None,
                                   pause_seconds: float = 0.0,
                                   stop_after_quota_errors: int = 2,
                                   limit: int | None = None,
                                   log: Callable = print):
    """Run one pipeline over the questions, saving after EVERY question.

    * Rows already in checkpoint_path are kept and skipped, so a rerun
      continues where it stopped. Grade columns already in the file are
      kept; a row that is run again loses its old grade.
    * Rows that failed because of the API (quota, server or network errors)
      are tried again on the next run. Rows that failed inside the pipeline
      (for example a citation check) are final and count as technical errors.
    * After stop_after_quota_errors questions in a row hit HTTP 429, the run
      stops and says so, instead of filling the file with errors.

    Returns (all_rows_df, info) where info has done, attempted, remaining,
    stopped_for_quota.
    """
    import pandas as pd

    if os.path.exists(checkpoint_path):
        existing = load_generation_results(checkpoint_path)
        unknown = set(existing.columns) - set(GENERATION_COLUMNS) - set(GRADE_RESULT_COLUMNS)
        if unknown:
            raise ValueError(f"{checkpoint_path} has unexpected columns {sorted(unknown)}; "
                             "it is not a generation checkpoint")
        rows = existing.to_dict("records")
        columns = GENERATION_COLUMNS + [c for c in GRADE_RESULT_COLUMNS if c in existing]
    else:
        rows = []
        columns = list(GENERATION_COLUMNS)

    index = {(r["pipeline"], str(r["question_id"])): i for i, r in enumerate(rows)}
    finished = {qid for (p, qid), i in index.items()
                if p == pipeline and rows[i].get("error_kind", "") not in RETRYABLE_ERROR_KINDS}
    todo = [q for _, q in questions_df.iterrows() if str(q["question_id"]) not in finished]
    if limit is not None:
        todo = todo[:limit]

    total = len(questions_df)
    info = {"pipeline": pipeline, "already_done": len(finished), "attempted": 0,
            "stopped_for_quota": False}
    quota_streak = 0
    for q in todo:
        response, wall, calls, codes = _call_pipeline(answer_fn, q["question"], counter)
        row = generation_row(q, response, wall, pipeline, calls, codes)
        key = (pipeline, str(q["question_id"]))
        if key in index:
            rows[index[key]] = row
        else:
            index[key] = len(rows)
            rows.append(row)
        _atomic_write_csv(pd.DataFrame(rows, columns=columns), checkpoint_path)
        info["attempted"] += 1

        done_now = sum(1 for (p, _), i in index.items()
                       if p == pipeline and rows[i]["error_kind"] not in RETRYABLE_ERROR_KINDS)
        extra = f", {calls} API calls" if calls is not None else ""
        kind = f" [{row['error_kind']}]" if row["error_kind"] else ""
        log(f"[{pipeline} {done_now}/{total}] {row['question_id']} {row['status']}{kind} "
            f"{float(row['response_time_seconds']):.1f}s{extra}")

        quota_streak = quota_streak + 1 if row["error_kind"] == "api_quota" else 0
        if stop_after_quota_errors and quota_streak >= stop_after_quota_errors:
            info["stopped_for_quota"] = True
            log(f"STOPPED: {quota_streak} questions in a row hit the Gemini quota (HTTP 429). "
                "Everything so far is saved. Run the same command later to continue.")
            break
        if pause_seconds:
            time.sleep(pause_seconds)

    df = pd.DataFrame(rows, columns=columns)
    mine = df[df["pipeline"] == pipeline]
    info["remaining"] = total - int((~mine["error_kind"].isin(RETRYABLE_ERROR_KINDS)).sum())
    return df, info


def grade_template(results_df):
    """Rows to grade, with the automatic cases already filled in.

    Answerable questions the pipeline did not answer (declined or ERROR)
    get 0 automatically. Unanswerable questions are scored by
    abstained_correctly instead, so they are not in this file.
    """
    import pandas as pd

    rows = []
    for _, r in results_df[results_df["answerable"] == True].iterrows():  # noqa: E712
        auto = r["status"] != STATUS_ANSWERED
        rows.append({
            "pipeline": r["pipeline"], "question_id": r["question_id"],
            "answer_fingerprint": r["answer_fingerprint"],
            "answer_correct": 0.0 if auto else None,
            "grading_note": f"no answer given ({r['status']})" if auto else "",
            "grader": "automatic" if auto else "",
        })
    return pd.DataFrame(rows, columns=GRADE_COLUMNS)


def apply_grades(results_df, grades_df):
    """Add answer_correct, grading_note and grader to the results.

    A grade is used only if its answer_fingerprint matches the current
    answer. Returns (merged_df, stale_grades_df).
    """
    grades = grades_df[GRADE_COLUMNS].copy()
    for df in (grades,):
        df["question_id"] = df["question_id"].astype(str)
    left = results_df.drop(columns=[c for c in ("answer_correct", "grading_note", "grader")
                                    if c in results_df]).copy()
    left["question_id"] = left["question_id"].astype(str)
    merged = left.merge(grades, on=["pipeline", "question_id", "answer_fingerprint"], how="left")
    keys = set(zip(left["pipeline"], left["question_id"], left["answer_fingerprint"]))
    stale = grades[[k not in keys for k in zip(grades["pipeline"], grades["question_id"],
                                               grades["answer_fingerprint"])]]
    bad = merged["answer_correct"].dropna()
    if not bad.isin([0, 0.5, 1]).all():
        raise ValueError("answer_correct must be 0, 0.5 or 1")
    return merged, stale


def _rate(series) -> float:
    valid = [v for v in series if v is not None and not (isinstance(v, float) and v != v)]
    return float(sum(float(v) for v in valid) / len(valid)) if valid else float("nan")


def summarize_generation(results_df, by_category: bool = False):
    """One row per pipeline (and per category if by_category). Rates skip rows that do not apply."""
    import pandas as pd

    df = results_df.copy()
    if "answer_correct" not in df:
        df["answer_correct"] = None
    groups = [("all", df)]
    if by_category:
        groups += list(df.groupby("category", sort=False))

    rows = []
    for category, part in groups:
        for pipeline, g in part.groupby("pipeline", sort=False):
            answerable = g[g["answerable"] == True]  # noqa: E712
            unanswerable = g[g["answerable"] == False]  # noqa: E712
            graded = answerable["answer_correct"].dropna()
            fully_graded = len(graded) == len(answerable)
            end_to_end = (list(answerable["answer_correct"].astype(float))
                          + [1.0 if v is True else 0.0 for v in unanswerable["abstained_correctly"]])
            api_calls = pd.to_numeric(g.get("api_calls"), errors="coerce") if "api_calls" in g else None
            rows.append({
                "pipeline": pipeline,
                "category": category,
                "n_questions": len(g),
                "n_answerable": len(answerable),
                "n_unanswerable": len(unanswerable),
                "answer_correctness": float(graded.astype(float).mean()) if len(graded) else float("nan"),
                "n_graded": len(graded),
                "end_to_end_accuracy": (sum(end_to_end) / len(end_to_end)
                                        if fully_graded and end_to_end else float("nan")),
                "answered_rate_on_answerable": _rate(answerable["status"] == STATUS_ANSWERED),
                "false_abstention_rate": _rate(answerable.get("false_abstention", [])),
                "citation_page_match": _rate(answerable["citation_page_match"]),
                "citation_page_precision": _rate(answerable.get("citation_page_precision", [])),
                "abstention_accuracy": _rate(unanswerable["abstained_correctly"]),
                # Declined in either way (INSUFFICIENT_INFORMATION or a clarification
                # request) instead of answering; ERROR rows are left out.
                "unanswerable_declined_rate": _rate(
                    unanswerable.loc[unanswerable["status"] != STATUS_ERROR, "status"]
                    .isin(DECLINE_STATUSES)),
                "technical_errors": int((g["technical_error"] == True).sum()),  # noqa: E712
                "api_quota_errors": int((g.get("error_kind", pd.Series(dtype=str)) == "api_quota").sum()),
                "mean_token_f1": _rate(answerable.get("token_f1", [])),
                "mean_response_seconds": float(pd.to_numeric(g["response_time_seconds"]).mean()),
                "median_response_seconds": float(pd.to_numeric(g["response_time_seconds"]).median()),
                "mean_api_calls": (float(api_calls.mean()) if api_calls is not None
                                   and api_calls.notna().any() else float("nan")),
                "mean_seconds_excluding_builtin_pauses": (
                    float(pd.to_numeric(g["seconds_excluding_builtin_pauses"]).mean())
                    if "seconds_excluding_builtin_pauses" in g else float("nan")),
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
        gen = generation_summary
        if "category" in gen:
            gen = gen[gen["category"] == "all"]
        names = list(gen["pipeline"])
        xs = range(len(names))
        ax.bar([x - 0.2 for x in xs], gen["mean_response_seconds"], 0.4,
               color="tab:orange", label="as measured")
        if "mean_seconds_excluding_builtin_pauses" in gen:
            ax.bar([x + 0.2 for x in xs], gen["mean_seconds_excluding_builtin_pauses"], 0.4,
                   color="tab:green", label=f"minus the {BUILTIN_PAUSE_SECONDS:.0f} s pause per API call")
            ax.legend(fontsize=8)
        ax.set_xticks(list(xs))
        ax.set_xticklabels(names)
        ax.set_title("Answer generation")
        ax.set_ylabel("Mean seconds per question")

    fig.suptitle("Response time comparison")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def save_generation_graph(generation_summary,
                          path: str = "results/graphs/generation_comparison.png") -> str:
    """Baseline vs agentic RAG: quality rates side by side, errors in the title of each bar group."""
    import os
    plt = _pyplot()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    overall = generation_summary
    if "category" in overall:
        overall = overall[overall["category"] == "all"]
    metrics = [("answer_correctness", "Answer\ncorrectness"),
               ("citation_page_match", "Citation\npage match"),
               ("abstention_accuracy", "Abstention\naccuracy"),
               ("answered_rate_on_answerable", "Answered\n(answerable)"),
               ("false_abstention_rate", "False\nabstention")]
    metrics = [(c, label) for c, label in metrics if c in overall]
    pipelines = list(overall["pipeline"])
    width = 0.8 / max(1, len(pipelines))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for i, (_, row) in enumerate(overall.iterrows()):
        xs = [m + (i - (len(pipelines) - 1) / 2) * width for m in range(len(metrics))]
        values = [row[c] for c, _ in metrics]
        bars = ax.bar(xs, [0 if v != v else v for v in values], width,
                      label=f"{row['pipeline']} ({int(row['technical_errors'])} technical errors)")
        for bar, v in zip(bars, values):
            ax.annotate("n/a" if v != v else f"{v:.2f}", (bar.get_x() + bar.get_width() / 2,
                        bar.get_height()), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([label for _, label in metrics])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Rate")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    n = int(overall["n_questions"].iloc[0]) if len(overall) else 0
    ax.set_title(f"Baseline vs agentic RAG ({n} questions per pipeline)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
