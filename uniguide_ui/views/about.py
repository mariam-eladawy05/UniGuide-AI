"""About UniGuide AI: project overview, dataset and team roles."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from uniguide_ui import components as ui
from uniguide_ui import results as R
from uniguide_ui.theme import logo
from uniguide_ui.views.dashboard import show_chart

# Roles and branches as listed in README.md ("Team Responsibilities").
TEAM = [
    ("🧠", "Lead NLP and AI Engineer", "core-nlp-rag",
     ["TF-IDF, BM25, dense and hybrid retrieval", "Gemini RAG pipeline and citation validation",
      "Autonomous agent with evidence assessment", "Integration and revision"]),
    ("🗂️", "Data Preparation Engineer", "data-preparation",
     ["PDF extraction and cleaning", "Page-level chunking with metadata", "60-question evaluation dataset"]),
    ("📊", "Evaluation and Application Engineer", "evaluation-app",
     ["Retrieval and generation evaluation", "Metrics, graphs and test suite", "This Streamlit application"]),
]


def render() -> None:
    stats = R.read_json("dataset_stats") or {}
    kb, ev = stats.get("knowledge_base", {}), stats.get("evaluation_dataset", {})

    st.markdown(
        f"<div class='ug-card' style='display:flex;gap:22px;align-items:center;padding:26px 28px;margin-bottom:6px'>"
        f"<div>{logo(84)}</div><div><span class='ug-eyebrow'>🎓 About</span>"
        "<h1 style='font-size:2.1rem;font-weight:800;letter-spacing:-0.03em;margin:10px 0 4px 0'>UniGuide AI</h1>"
        "<p style='margin:0;font-size:1rem'>An intelligent university regulations and academic advisor. Students ask in plain "
        "language; UniGuide finds the relevant catalog pages and answers with verifiable citations, or says clearly "
        "when the catalog does not cover the question.</p>"
        "<p style='margin:8px 0 0 0;font-size:.85rem;color:#6B739A'>Natural Language Processing final project, 2026</p></div></div>",
        unsafe_allow_html=True)

    st.markdown("<div class='ug-section-title'>Why we built it</div>", unsafe_allow_html=True)
    st.markdown("""<div class='ug-grid c3'>
<div class='ug-card'><h3>📚 The problem</h3><p>University regulations are spread across a catalog of thousands of pages, so finding one rule is slow and easy to get wrong.</p></div>
<div class='ug-card'><h3>🔗 Our approach</h3><p>Retrieval-augmented generation: search the catalog first, then let Gemini answer only from the retrieved evidence, with page citations that are checked.</p></div>
<div class='ug-card'><h3>🤖 The agentic step</h3><p>An agent plans the search, judges whether the evidence is enough, searches again when something is missing, and declines when it should.</p></div>
</div>""", unsafe_allow_html=True)

    st.markdown("<div class='ug-section-title'>Dataset</div>", unsafe_allow_html=True)
    if kb:
        cards = [
            ui.kpi_card("Catalog pages", f"{kb.get('total_pdf_pages', 0):,}", "UF Undergraduate Catalog 2025-2026"),
            ui.kpi_card("Pages indexed", f"{kb.get('indexed_pages', '?')}", f"<b>{kb.get('page_coverage_percent', '?')}%</b> of selected pages"),
            ui.kpi_card("Knowledge chunks", f"{kb.get('total_chunks', '?')}", f"avg <b>{kb.get('average_chunk_words', '?')}</b> words"),
            ui.kpi_card("Evaluation questions", f"{ev.get('total_questions', '?')}",
                        f"{ev.get('answerable_questions', '?')} answerable · {ev.get('unanswerable_questions', '?')} unanswerable"),
        ]
        st.markdown(f"<div class='ug-grid c4'>{''.join(cards)}</div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        sections = kb.get("chunks_by_section") or {}
        if sections:
            df = pd.DataFrame({"Section": list(sections), "Chunks": list(sections.values())})
            chart = alt.Chart(df).mark_arc(innerRadius=62, cornerRadius=6, padAngle=0.02).encode(
                theta="Chunks:Q",
                color=alt.Color("Section:N", scale=alt.Scale(range=["#818CF8", "#A78BFA", "#38BDF8", "#F472B6"]),
                                legend=alt.Legend(orient="bottom", columns=1, title=None, labelLimit=0)),
                tooltip=["Section", "Chunks"])
            with c1:
                show_chart(chart.properties(title="Knowledge base chunks by catalog section", height=300))
        by_cat = ev.get("questions_by_category") or {}
        if by_cat:
            df = pd.DataFrame({"Category": [c.title() for c in by_cat], "Questions": list(by_cat.values())})
            chart = alt.Chart(df).mark_bar(cornerRadiusEnd=8, size=30).encode(
                y=alt.Y("Category:N", title=None, sort="-x"), x=alt.X("Questions:Q"),
                color=alt.Color("Category:N", legend=None, scale=alt.Scale(range=["#A78BFA", "#38BDF8", "#F472B6"])),
                tooltip=["Category", "Questions"])
            with c2:
                show_chart(chart.properties(title="Evaluation questions by category", height=300))
        st.caption("From results/dataset_statistics.json. Source: https://catalog.ufl.edu/ (2025-2026 edition).")
    else:
        st.markdown(ui.notice_html("info", "Dataset statistics not found", "results/dataset_statistics.json is missing."),
                    unsafe_allow_html=True)

    st.markdown("<div class='ug-section-title'>Team contributions</div>", unsafe_allow_html=True)
    cards = "".join(
        f"<div class='ug-card'><h3>{icon} {ui.esc(role)}</h3><p><span class='ug-badge violet'>branch {ui.esc(branch)}</span></p>"
        f"<ul>{''.join(f'<li>{ui.esc(item)}</li>' for item in items)}</ul></div>"
        for icon, role, branch, items in TEAM)
    st.markdown(f"<div class='ug-grid c3'>{cards}</div>", unsafe_allow_html=True)

    st.markdown("<div class='ug-section-title'>Built with</div>", unsafe_allow_html=True)
    stack = ["Python 3.11", "PyMuPDF", "scikit-learn TF-IDF", "rank-bm25", "Sentence Transformers", "FAISS",
             "Google Gemini", "Streamlit", "Altair", "pandas", "pytest"]
    st.markdown("<div class='ug-pill-row' style='justify-content:flex-start'>" +
                "".join(f"<span class='ug-pill'>{ui.esc(s)}</span>" for s in stack) + "</div>", unsafe_allow_html=True)

    st.write("")
    st.markdown(ui.notice_html(
        "info", "Educational project",
        "UniGuide AI is a university course project. It is not affiliated with the University of Florida, is based on "
        "selected sections of the 2025-2026 catalog, and does not replace official academic advising."),
        unsafe_allow_html=True)
