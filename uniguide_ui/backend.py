"""Calls the lead's real pipelines. No retrieval or generation logic lives here.

* Agentic RAG -> src.agent.agent_answer_question (the app's primary pipeline,
  as CORE_NLP_HANDOVER.md section 15 asks).
* Baseline RAG -> src.rag.answer_question.

get_answer() never raises. When something fails outside the pipeline (no API
key, the modules cannot load, an unexpected exception) it returns a response
with status ERROR and an "app_error" entry that the page shows as a friendly
message. Exception details go to the terminal log only, never to the page.
"""

from __future__ import annotations

import importlib
import logging
import os
import time
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PIPELINES = {
    "agentic": ("Agentic RAG", "src.agent", "agent_answer_question"),
    "baseline": ("Baseline RAG", "src.rag", "answer_question"),
}
DEFAULT_PIPELINE = "agentic"

log = logging.getLogger("uniguide.app")


def api_key_present() -> bool:
    """True if GEMINI_API_KEY is set in the environment or the local .env file.

    Only its presence is checked; the key itself is never read out or shown.
    """
    try:
        from dotenv import load_dotenv
        load_dotenv(PROJECT_ROOT / ".env", override=False)
    except ImportError:
        pass
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    return bool(key) and key != "YOUR_ACTUAL_API_KEY"  # the placeholder in .env.example


@st.cache_resource(show_spinner=False)
def load_pipeline(module_name: str, function_name: str):
    """Import the lead's module once per server process and reuse it."""
    module = importlib.import_module(module_name)
    return getattr(module, function_name)


def app_error(title: str, message: str, hint: str = "") -> dict:
    return {
        "answer": message,
        "status": "ERROR",
        "citations": [],
        "tools_used": [],
        "app_error": {"title": title, "message": message, "hint": hint},
    }


def get_answer(question: str, pipeline_key: str) -> dict:
    """Ask the chosen real pipeline. Always returns a response dict."""
    if pipeline_key not in PIPELINES:
        return app_error("Unknown pipeline", f"There is no pipeline called {pipeline_key!r}.")
    if not api_key_present():
        return app_error(
            "Gemini API key not found",
            "UniGuide AI needs a Gemini API key to write answers.",
            "Copy .env.example to .env, put your key after GEMINI_API_KEY=, then restart the app. "
            "Never commit the .env file.")
    _, module_name, function_name = PIPELINES[pipeline_key]
    start = time.perf_counter()
    try:
        answer_fn = load_pipeline(module_name, function_name)
    except Exception:
        log.exception("Could not load %s.%s", module_name, function_name)
        return app_error(
            "The answering pipeline could not start",
            "The retrieval models or the project modules could not be loaded.",
            "Check that requirements.txt is installed in this environment and that the machine is online "
            "the first time, so the embedding model can download. Details are in the terminal.")
    try:
        result = answer_fn(question)
    except Exception:
        log.exception("Pipeline %s raised", pipeline_key)
        return app_error("Something went wrong",
                         "A technical issue stopped the advisor before it could answer.",
                         "Please try again. Details are in the terminal.")
    if not isinstance(result, dict):
        return app_error("Unexpected response", "The pipeline returned something the app cannot read.")
    result = dict(result)
    result["wall_seconds"] = round(time.perf_counter() - start, 3)
    return result
