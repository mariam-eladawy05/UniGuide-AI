"""
UniGuide AI - Streamlit application.

Run from the repository root:
    python -m streamlit run app.py

Pages (sidebar):
  * AI Academic Advisor  - chat with the real Agentic RAG (default) or Baseline RAG pipeline
  * Evaluation Dashboard - the project's real results from results/
  * System Architecture  - how the NLP, RAG and agent pipelines work
  * About UniGuide AI    - project, dataset and team

The app never retrieves or generates anything itself. It calls the lead's
functions (src.agent.agent_answer_question and src.rag.answer_question) and
draws their response; see uniguide_ui/backend.py. The lead's modules are
imported on the first question, not at startup, because loading the
embedding model takes a while.
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="UniGuide AI · Academic Advisor", page_icon="🎓", layout="wide",
                   initial_sidebar_state="expanded")

from uniguide_ui import backend, history, state, theme  # noqa: E402
from uniguide_ui.compat import stretch  # noqa: E402
from uniguide_ui.views import about, advisor, architecture, dashboard  # noqa: E402

VIEWS = {"advisor": advisor, "dashboard": dashboard, "architecture": architecture, "about": about}


def sidebar() -> None:
    ss = st.session_state
    with st.sidebar:
        st.markdown(
            f"<div class='ug-brand'>{theme.logo(42)}<div><div class='ug-brand-name'>UniGuide <span>AI</span></div>"
            "<div class='ug-brand-tag'>Academic regulations advisor</div></div></div>", unsafe_allow_html=True)

        st.button("New conversation", icon=":material/add:", type="primary", key="nav_new",
                  on_click=state.start_new_conversation, **stretch(st.button))

        st.markdown("<div class='ug-side-label'>Navigate</div>", unsafe_allow_html=True)
        for key, (label, icon) in state.PAGES.items():
            st.button(f"{icon}  {label}", key=f"nav_{key}", on_click=state.go_to, args=(key,),
                      type="primary" if ss[state.PAGE] == key else "secondary", **stretch(st.button))

        st.markdown("<div class='ug-side-label'>Answering pipeline</div>", unsafe_allow_html=True)
        st.radio("Answering pipeline", list(backend.PIPELINES), key=state.PIPELINE,
                 format_func=lambda k: backend.PIPELINES[k][0], label_visibility="collapsed",
                 captions=["Plans, checks evidence, searches again", "Single hybrid search, then answer"])

        conversations = history.sorted_conversations(ss[state.CONVERSATIONS])
        if conversations:
            st.markdown("<div class='ug-side-label'>Recent conversations</div>", unsafe_allow_html=True)
            for conv in conversations[:12]:
                current = conv["id"] == ss[state.CURRENT] and ss[state.PAGE] == "advisor"
                st.button(f"💬  {conv['title']}", key=f"conv_{conv['id']}", on_click=state.open_conversation,
                          args=(conv["id"],), type="primary" if current else "secondary",
                          help=f"{len(conv['turns'])} question(s)", **stretch(st.button))
            st.button("Clear history", icon=":material/delete:", key="clear_history", type="tertiary",
                      on_click=state.clear_history)

        key_ok = backend.api_key_present()
        st.markdown(
            "<div class='ug-side-footer'>"
            f"<span class='ug-dot' style='background:{'#34D399' if key_ok else '#F87171'}'></span> "
            f"Gemini key {'detected' if key_ok else 'not found'}<br>"
            "UF Undergraduate Catalog 2025-2026<br>Educational project, not official advice.</div>",
            unsafe_allow_html=True)


def main() -> None:
    theme.inject()
    state.init()
    sidebar()
    VIEWS[st.session_state[state.PAGE]].render()


main()
