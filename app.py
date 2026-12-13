"""
UniGuide AI - Streamlit interface (Teammate 2).

Run from the repository root:
    python -m streamlit run app.py

Pipelines (chosen in the sidebar):
  * Agentic RAG (default): src.agent.agent_answer_question, as the lead's
    handover asks for the main app.
  * Baseline RAG: src.rag.answer_question.
  * Mock: a fixed, clearly labelled demo response. It never imports the
    lead's modules, so the app still opens if they or the API key are
    missing. Mock text is NOT catalog policy.

The app does not repeat any retrieval or generation logic. It only calls the
lead's functions and displays their response (TECHNICAL_INTERFACES.md
sections 5 and 8). The lead's modules are imported the first time a real
question is asked, not at startup, because loading the embedding model is slow.
"""

from __future__ import annotations

import importlib
import logging
import os
import time
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
MOCK_LABEL = "MOCK RESPONSE - demo data only, not a real catalog answer"

PIPELINES = {
    "Agentic RAG": ("src.agent", "agent_answer_question"),
    "Baseline RAG": ("src.rag", "answer_question"),
    "Mock (demo only)": None,
}

# How each status from TECHNICAL_INTERFACES.md is shown.
STATUS_STYLE = {
    "ANSWERED": ("success", "Answered from the catalog"),
    "INSUFFICIENT_INFORMATION": ("info", "The catalog sections we have do not answer this"),
    "CLARIFICATION_REQUIRED": ("warning", "Please clarify or rephrase your question"),
    "ERROR": ("error", "Something went wrong. Please try again"),
    "MOCK": ("warning", MOCK_LABEL),
}

log = logging.getLogger("uniguide.app")


# --------------------------------------------------------------------------
# Getting an answer
# --------------------------------------------------------------------------


def mock_answer(question: str) -> dict:
    """A fixed fake response with the same fields as a real one."""
    return {
        "answer": f"[{MOCK_LABEL}] The real answer to your question would appear here.",
        "status": "MOCK",
        "citations": [{
            "document": "[MOCK] Not a real document",
            "page": 0,
            "section": "[MOCK]",
            "excerpt": "[MOCK] Example excerpt. Not from the catalog.",
        }],
        "tools_used": ["mock_responder"],
        "response_time_seconds": 0.0,
    }


def api_key_present() -> bool:
    """True if GEMINI_API_KEY is set in the environment or the local .env file.

    We only check that it exists; the key itself is never displayed.
    """
    try:
        from dotenv import load_dotenv
        load_dotenv(PROJECT_ROOT / ".env", override=False)
    except ImportError:
        pass
    return bool(os.environ.get("GEMINI_API_KEY"))


@st.cache_resource(show_spinner="Loading the retrieval models (first question only)...")
def load_pipeline(module_name: str, function_name: str):
    """Import the lead's module once and reuse it for every question."""
    module = importlib.import_module(module_name)
    return getattr(module, function_name)


def get_answer(question: str, pipeline_name: str) -> dict:
    """Call the chosen pipeline and always return a response dict, never raise."""
    target = PIPELINES[pipeline_name]
    if target is None:
        return mock_answer(question)
    if not api_key_present():
        return error_response(
            "No Gemini API key found. Copy .env.example to .env, add your "
            "GEMINI_API_KEY (never commit it), then restart the app.")
    try:
        answer_fn = load_pipeline(*target)
    except Exception:
        log.exception("Could not load %s", target)  # details go to the terminal only
        return error_response(
            "The answering pipeline could not be loaded. Check that you are on a "
            "branch with the lead's src modules and that requirements are installed.")
    try:
        return answer_fn(question)
    except Exception:
        log.exception("Pipeline failed")
        return error_response("A technical issue stopped the advisor. Please try again.")


def error_response(message: str) -> dict:
    return {"answer": message, "status": "ERROR", "citations": [], "tools_used": []}


# --------------------------------------------------------------------------
# Page layout
# --------------------------------------------------------------------------

st.set_page_config(page_title="UniGuide AI", page_icon="🎓")
st.title("UniGuide AI")
st.caption("Citation-based academic advisor built on the University of Florida "
           "2025-2026 undergraduate catalog. An educational project, not official advice.")

pipeline_name = st.sidebar.radio("Answering pipeline", list(PIPELINES), index=0)
show_trace = st.sidebar.checkbox("Show agent steps", value=False)
if PIPELINES[pipeline_name] is None:
    st.warning(f"⚠️ {MOCK_LABEL}. Choose a RAG pipeline in the sidebar for real answers.")

question = st.text_area("Your question",
                        placeholder="For example: Is Early Action admission binding at UF?")

if st.button("Ask", type="primary"):
    if not question.strip():
        st.info("Please type a question first.")
    else:
        start = time.perf_counter()
        with st.spinner("Searching the catalog and writing an answer..."):
            result = get_answer(question.strip(), pipeline_name)
        wall_seconds = time.perf_counter() - start

        status = result.get("status", "ERROR")
        kind, label = STATUS_STYLE.get(status, ("info", status))
        getattr(st, kind)(f"{label} ({status})")

        st.subheader("Answer")
        st.write(result.get("answer") or "_No answer returned._")

        col1, col2 = st.columns(2)
        col1.metric("Pipeline time", f"{result.get('response_time_seconds', wall_seconds):.1f} s")
        col2.metric("Total wait", f"{wall_seconds:.1f} s")

        st.subheader("Citations")
        citations = result.get("citations") or []
        if citations:
            for c in citations:
                st.markdown(f"**{c.get('document', 'Document')}, page {c.get('page', '?')}**"
                            + (f", {c['section']}" if c.get("section") else ""))
                st.caption(c.get("excerpt") or "_No excerpt._")
        else:
            st.caption("No citations.")

        st.subheader("Tools used")
        st.write(", ".join(map(str, result.get("tools_used") or [])) or "None")

        if show_trace and result.get("trace"):
            with st.expander("Agent steps"):
                st.write(f"Retrieval rounds: {result.get('retrieval_rounds', '?')}, "
                         f"evidence chunks: {result.get('evidence_count', '?')}")
                st.json(result["trace"])
