"""Read the project's real result files and real configuration values.

Nothing here computes a new experimental number. The dashboard shows what
src/evaluation.py and scripts/run_generation_eval.py wrote to results/, and
the architecture page reads constants straight from the lead's source files
(by parsing them, not importing them, so no model is loaded).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"

FILES = {
    "retrieval_metrics": RESULTS / "metrics.csv",
    "retrieval_per_question": RESULTS / "retrieval_results.csv",
    "generation_metrics": RESULTS / "generation_metrics.csv",
    "generation_results": RESULTS / "generation_results.csv",
    "app_check": RESULTS / "app_check.csv",
    "dataset_stats": RESULTS / "dataset_statistics.json",
    "questions": PROJECT_ROOT / "data" / "evaluation" / "questions.csv",
}

METHOD_LABELS = {"tfidf": "TF-IDF", "bm25": "BM25", "dense": "Dense (MiniLM + FAISS)", "hybrid": "Hybrid (RRF)"}
RETRIEVAL_METRICS = {
    "hit_rate_at_k": "Hit Rate@K",
    "mrr_at_k": "MRR@K",
    "recall_at_k": "Recall@K",
    "precision_at_k": "Precision@K",
}
GENERATION_METRICS = {
    "answer_correctness": "Answer correctness",
    "end_to_end_accuracy": "End-to-end accuracy",
    "citation_page_match": "Citation page match",
    "citation_page_precision": "Citation page precision",
    "abstention_accuracy": "Abstention accuracy",
    "unanswerable_declined_rate": "Unanswerable declined",
    "answered_rate_on_answerable": "Answered rate (answerable)",
    "false_abstention_rate": "False abstention rate",
}


def read_csv(name: str) -> pd.DataFrame | None:
    """The named results CSV, or None if it is missing or unreadable."""
    path = FILES[name]
    try:
        return pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError, pd.errors.ParserError, OSError):
        return None


def read_json(name: str) -> dict | None:
    try:
        return json.loads(FILES[name].read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError, OSError):
        return None


def best_retrieval(metrics: pd.DataFrame, metric: str = "hit_rate_at_k", k: int = 5) -> dict | None:
    """The method with the highest value of `metric` at `k` (ties keep file order)."""
    if metrics is None or metrics.empty or metric not in metrics:
        return None
    rows = metrics[metrics["k"] == k]
    if rows.empty:
        return None
    row = rows.loc[rows[metric].idxmax()]
    return {"method": row["method"], "value": float(row[metric]), "k": int(k)}


def generation_overall(gen_metrics: pd.DataFrame | None) -> dict:
    """{pipeline: row-as-dict} for the category 'all' rows."""
    if gen_metrics is None or gen_metrics.empty:
        return {}
    rows = gen_metrics[gen_metrics["category"] == "all"]
    return {r["pipeline"]: r for r in rows.to_dict("records")}


def parse_list(value) -> list:
    """Lists stored as JSON text in the results CSVs."""
    if isinstance(value, list):
        return value
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    try:
        parsed = json.loads(str(value))
    except ValueError:
        return []
    return parsed if isinstance(parsed, list) else []


def run_window(gen_results: pd.DataFrame | None) -> tuple[str, str] | None:
    """First and last run_at timestamps in generation_results.csv."""
    if gen_results is None or "run_at" not in gen_results or gen_results["run_at"].dropna().empty:
        return None
    stamps = sorted(gen_results["run_at"].dropna().astype(str))
    return stamps[0], stamps[-1]


def read_constants(relative_path: str, names: list[str]) -> dict:
    """Read simple top-level constants from a source file without importing it."""
    values = {}
    try:
        tree = ast.parse((PROJECT_ROOT / relative_path).read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return values
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in names:
                try:
                    values[name] = ast.literal_eval(node.value)
                except ValueError:
                    # e.g. os.getenv("GEMINI_MODEL", "default"): keep the literal default.
                    call = node.value
                    if isinstance(call, ast.Call) and len(call.args) == 2:
                        try:
                            values[name] = ast.literal_eval(call.args[1])
                        except ValueError:
                            pass
    return values


def system_config() -> dict:
    """Real configuration values from src/retrieval.py, src/rag.py and src/agent.py."""
    config = {}
    config.update(read_constants("src/retrieval.py", [
        "EMBEDDING_MODEL_NAME", "PASSAGE_MAX_TOKENS", "PASSAGE_OVERLAP", "RRF_CONSTANT",
        "HYBRID_CANDIDATE_K", "RETRIEVAL_WEIGHTS"]))
    config.update(read_constants("src/rag.py", ["GEMINI_MODEL", "MAX_API_ATTEMPTS"]))
    config.update(read_constants("src/agent.py", [
        "AGENT_MAX_RETRIEVAL_ROUNDS", "AGENT_INITIAL_K", "AGENT_ADDITIONAL_K", "AGENT_MAX_CONTEXT_CHUNKS",
        "AGENT_AVAILABLE_METHODS", "AGENT_AVAILABLE_ACTIONS", "AGENT_NEIGHBOR_ANCHORS",
        "MAX_ASSESSMENT_ATTEMPTS"]))
    return config
