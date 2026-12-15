"""AI Academic Advisor: the chat page.

Every answer comes from the lead's real pipelines through backend.get_answer.
Answers are stored in st.session_state (and the local history file) before
they are drawn, so a rerun never loses them. That fixes the old app's bug,
where the answer only existed inside `if st.button(...)` and vanished as soon
as any other widget (for example the "Show agent steps" box) was touched.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from uniguide_ui import backend, components as ui, history, state
from uniguide_ui.compat import stretch
from uniguide_ui.results import FILES
from uniguide_ui.theme import logo

# Suggested questions are real questions from teammate 1's evaluation dataset.
SUGGESTED = [
    ("Q005", "🎓", "Admissions"),
    ("Q043", "🔀", "Transfer scenario"),
    ("Q021", "📈", "Academic standing"),
    ("Q041", "🧩", "Minors scenario"),
    ("Q024", "💳", "Fees and refunds"),
    ("Q053", "🚫", "Personal record (should decline)"),
]

STATUS_NOTES = {
    "INSUFFICIENT_INFORMATION": ("info", "The catalog does not cover this",
                                 "The advisor declined instead of guessing, because the catalog sections it searches "
                                 "do not answer this question."),
    "CLARIFICATION_REQUIRED": ("warn", "More detail needed",
                               "This question depends on personal records or needs more detail. Try rephrasing it "
                               "as a general policy question."),
    "ERROR": ("err", "The pipeline reported a technical error",
              "Nothing was made up. You can ask again, or switch pipeline in the sidebar."),
}


@st.cache_data(show_spinner=False)
def suggested_questions() -> list[dict]:
    """The suggested questions' text, read from data/evaluation/questions.csv."""
    try:
        q = pd.read_csv(FILES["questions"]).set_index("question_id")
    except (OSError, ValueError, KeyError):
        return []
    return [{"id": qid, "icon": icon, "topic": topic, "text": q.loc[qid, "question"]}
            for qid, icon, topic in SUGGESTED if qid in q.index]


def _ask(question: str) -> None:
    st.session_state[state.PENDING] = question


def render_welcome() -> None:
    key_ok = backend.api_key_present()
    pipeline = st.session_state.get(state.PIPELINE, backend.DEFAULT_PIPELINE)
    st.markdown(
        f"<div class='ug-hero'><div class='ug-hero-logo'>{logo(76)}</div>"
        "<h1>Your <span>AI academic advisor</span></h1>"
        "<p>Ask about admissions, academic standing, registration, graduation or deadlines. Every answer "
        "comes from the University of Florida 2025-2026 undergraduate catalog, with the pages it used.</p>"
        "<div class='ug-pill-row'>"
        f"<span class='ug-pill'><span class='ug-dot' style='background:#A78BFA'></span>Pipeline <b>{ui.esc(ui.PIPELINE_LABELS[pipeline])}</b></span>"
        "<span class='ug-pill'><span class='ug-dot' style='background:#38BDF8'></span>Hybrid retrieval <b>TF-IDF · BM25 · MiniLM</b></span>"
        f"<span class='ug-pill'><span class='ug-dot' style='background:{'#34D399' if key_ok else '#F87171'}'></span>"
        f"Gemini key <b>{'detected' if key_ok else 'not found'}</b></span>"
        "</div></div>",
        unsafe_allow_html=True)
    if not key_ok:
        st.markdown(ui.notice_html(
            "warn", "Add your Gemini API key to get answers",
            "Copy .env.example to .env and put your key after GEMINI_API_KEY=, then restart the app. "
            "The key stays on this computer and is never shown here."), unsafe_allow_html=True)

    questions = suggested_questions()
    if questions:
        st.markdown("<div class='ug-section-title'>Try a question from our evaluation set</div>",
                    unsafe_allow_html=True)
        cols = st.columns(3)
        for i, q in enumerate(questions):
            with cols[i % 3]:
                st.button(f"{q['icon']}  {q['text']}", key=f"suggest_{q['id']}", help=f"{q['topic']} · {q['id']}",
                          on_click=_ask, args=(q["text"],), **stretch(st.button))


def render_turn(turn: dict) -> None:
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(ui.user_bubble(turn["question"]), unsafe_allow_html=True)
    with st.chat_message("assistant", avatar="🎓"):
        render_result(turn["result"], turn.get("pipeline", backend.DEFAULT_PIPELINE))


def render_result(result: dict, pipeline: str) -> None:
    status = result.get("status", "ERROR")
    st.markdown(f"<div class='ug-answer-head'>{ui.pipeline_badge(pipeline)}{ui.status_badge(status)}</div>",
                unsafe_allow_html=True)

    app_error = result.get("app_error")
    if app_error:
        st.markdown(ui.notice_html("err", app_error.get("title", "Something went wrong"),
                                   " ".join(x for x in (app_error.get("message"), app_error.get("hint")) if x)),
                    unsafe_allow_html=True)
        return

    st.markdown(ui.answer_html(result.get("answer")), unsafe_allow_html=True)
    if status in STATUS_NOTES:
        kind, title, text = STATUS_NOTES[status]
        st.markdown(ui.notice_html(kind, title, text), unsafe_allow_html=True)

    st.markdown(ui.stats_html(ui.answer_stats(result)), unsafe_allow_html=True)

    citations = result.get("citations") or []
    if citations:
        st.markdown("<div class='ug-section-title'>Sources</div>", unsafe_allow_html=True)
        st.markdown(ui.citation_cards_html(citations), unsafe_allow_html=True)

    trace = result.get("trace")
    if trace:
        with st.expander(f"Agent execution timeline · {len(trace)} steps", icon="🧠"):
            st.markdown(ui.timeline_html(trace), unsafe_allow_html=True)
    elif result.get("tools_used"):
        with st.expander(f"Pipeline steps · {len(result['tools_used'])} tools", icon="🛠️"):
            st.markdown(ui.tools_timeline_html(result["tools_used"], status), unsafe_allow_html=True)


def render() -> None:
    conversation = state.current_conversation()
    question = st.chat_input("Ask UniGuide about university regulations…", key="chat_box")
    pending = st.session_state.pop(state.PENDING, None)
    new_question = (question or pending or "").strip()

    if not conversation["turns"] and not new_question:
        render_welcome()
        return

    st.markdown(
        f"<div class='ug-page-head' style='margin-bottom:.6rem'><span class='ug-eyebrow'>✦ AI Academic Advisor</span>"
        f"<h1 style='font-size:1.5rem'>{ui.esc(conversation['title'] if conversation['turns'] else history.make_title(new_question))}</h1></div>",
        unsafe_allow_html=True)
    for turn in conversation["turns"]:
        render_turn(turn)

    if new_question:
        pipeline = st.session_state.get(state.PIPELINE, backend.DEFAULT_PIPELINE)
        with st.chat_message("user", avatar="🧑‍🎓"):
            st.markdown(ui.user_bubble(new_question), unsafe_allow_html=True)
        with st.chat_message("assistant", avatar="🎓"):
            placeholder = st.empty()
            placeholder.markdown(ui.loading_html(pipeline), unsafe_allow_html=True)
            result = backend.get_answer(new_question, pipeline)
            placeholder.empty()
        state.record_turn(new_question, pipeline, result)
        st.rerun()
