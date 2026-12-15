"""All session state for the app in one place.

Keys
  PAGE           which page is open (set only by navigation callbacks)
  PIPELINE       "agentic" or "baseline" (bound to the sidebar radio)
  CONVERSATIONS  {id: conversation}; loaded once from the history file
  CURRENT        id of the open conversation
  PENDING        a question chosen from a suggestion card, asked on this run

Navigation and conversation switches happen in on_click callbacks, which run
before the page is drawn, so the sidebar and the page never disagree.
"""

from __future__ import annotations

import streamlit as st

from uniguide_ui import backend, history

PAGE = "ug_page"
PIPELINE = "ug_pipeline"
CONVERSATIONS = "ug_conversations"
CURRENT = "ug_current"
PENDING = "ug_pending_question"

PAGES = {
    "advisor": ("AI Academic Advisor", "💬"),
    "dashboard": ("Evaluation Dashboard", "📊"),
    "architecture": ("System Architecture", "🧠"),
    "about": ("About UniGuide AI", "🎓"),
}


def init() -> None:
    ss = st.session_state
    ss.setdefault(PAGE, "advisor")
    ss.setdefault(PIPELINE, backend.DEFAULT_PIPELINE)
    if CONVERSATIONS not in ss:
        ss[CONVERSATIONS] = history.load_history()
    if ss.get(CURRENT) not in ss[CONVERSATIONS]:
        start_new_conversation(open_advisor=False)


def current_conversation() -> dict:
    ss = st.session_state
    return ss[CONVERSATIONS][ss[CURRENT]]


def go_to(page: str) -> None:
    st.session_state[PAGE] = page


def start_new_conversation(open_advisor: bool = True) -> None:
    """Open an empty conversation (reusing the current one if it is still empty)."""
    ss = st.session_state
    current = ss[CONVERSATIONS].get(ss.get(CURRENT))
    if current is None or current["turns"]:
        conversation = history.new_conversation()
        ss[CONVERSATIONS][conversation["id"]] = conversation
        ss[CURRENT] = conversation["id"]
    if open_advisor:
        ss[PAGE] = "advisor"
    ss.pop(PENDING, None)


def open_conversation(conversation_id: str) -> None:
    ss = st.session_state
    if conversation_id in ss[CONVERSATIONS]:
        # Drop an untouched empty conversation so it does not pile up.
        current = ss[CONVERSATIONS].get(ss.get(CURRENT))
        if current is not None and not current["turns"] and current["id"] != conversation_id:
            del ss[CONVERSATIONS][current["id"]]
        ss[CURRENT] = conversation_id
        ss[PAGE] = "advisor"


def record_turn(question: str, pipeline: str, result: dict) -> None:
    history.add_turn(current_conversation(), question, pipeline, result)
    history.save_history(st.session_state[CONVERSATIONS])


def clear_history() -> None:
    st.session_state[CONVERSATIONS] = {}
    history.save_history({})
    start_new_conversation()
