"""System Architecture: how UniGuide AI's NLP, RAG and agent pipelines fit together.

Configuration values are read from the lead's source files (src/retrieval.py,
src/rag.py, src/agent.py) and dataset numbers from results/dataset_statistics.json,
so this page stays in step with the real system.
"""

from __future__ import annotations

import streamlit as st

from uniguide_ui import components as ui
from uniguide_ui import results as R
from uniguide_ui.compat import stretch

NODE = 'shape=box style="rounded,filled" fontname="Inter" fontsize=11 fontcolor="#E7EAF6" color="#3B3F7A" fillcolor="#161F40" penwidth=1.2 margin="0.18,0.1"'
HL = 'fillcolor="#2E2470" color="#8B5CF6"'
DEC = 'shape=diamond style="filled" fontname="Inter" fontsize=10 fontcolor="#FDE68A" fillcolor="#2A2440" color="#FBBF24"'
EDGE = 'color="#7C6CF6" fontcolor="#9AA3C7" fontname="Inter" fontsize=9 arrowsize=0.7 penwidth=1.3'


def flow_html(nodes: list[tuple[str, str, str]], highlight: set[int] = frozenset()) -> str:
    parts = []
    for i, (kicker, title, desc) in enumerate(nodes):
        if i:
            parts.append("<div class='ug-flow-arrow'>➜</div>")
        cls = "ug-flow-node hl" if i in highlight else "ug-flow-node"
        parts.append(f"<div class='{cls}'><div class='n-k'>{ui.esc(kicker)}</div><div class='n-t'>{ui.esc(title)}</div>"
                     f"<div class='n-d'>{ui.esc(desc)}</div></div>")
    return f"<div class='ug-flow'>{''.join(parts)}</div>"


def agent_dot(cfg: dict) -> str:
    rounds = cfg.get("AGENT_MAX_RETRIEVAL_ROUNDS", "?")
    chunks = cfg.get("AGENT_MAX_CONTEXT_CHUNKS", "?")
    return f"""
digraph agent {{
  rankdir=LR; bgcolor="transparent"; nodesep=0.35; ranksep=0.35;
  node [{NODE}]; edge [{EDGE}];
  q [label="Student\\nquestion" {HL}];
  v [label="Local request\\nvalidation"];
  a [label="Request analysis\\n(Gemini)\\nchooses action + method"];
  d1 [label="Action?" {DEC}];
  r [label="Retrieve\\nTF-IDF / BM25 /\\ndense / hybrid"];
  n [label="Neighbour\\nexpansion"];
  e [label="Evidence\\nassessment\\n(Gemini)"];
  d2 [label="Enough\\nevidence?" {DEC}];
  f [label="Reformulate\\nquery + method"];
  g [label="Generate cited\\nanswer (Gemini)" {HL}];
  c [label="Citation\\nvalidation"];
  o [label="Answer + sources\\n+ execution trace" {HL}];
  x [label="Clarify or\\ndecline safely"];
  q -> v -> a -> d1;
  d1 -> r [label="RETRIEVE"];
  d1 -> x [label="CLARIFY /\\nINSUFFICIENT"];
  r -> n -> e -> d2;
  d2 -> g [label="sufficient /\\npartial"];
  d2 -> f [label="missing info\\n(≤ {rounds} rounds,\\n≤ {chunks} chunks)"];
  f -> r [constraint=false style=dashed];
  g -> c -> o;
  d2 -> x [label="insufficient" style=dashed];
}}"""


def baseline_dot() -> str:
    return f"""
digraph baseline {{
  rankdir=LR; bgcolor="transparent"; nodesep=0.3; ranksep=0.3;
  node [{NODE}]; edge [{EDGE}];
  q [label="Student\\nquestion" {HL}];
  v [label="Validate\\nquestion"];
  h [label="Hybrid retrieval\\n(RRF)"];
  ctx [label="Build evidence\\ncontext S1..Sn"];
  g [label="Gemini structured\\nJSON answer"];
  p [label="Parse\\nJSON"];
  c [label="Validate\\ncitations"];
  o [label="Answer +\\nsources" {HL}];
  q -> v -> h -> ctx -> g -> p -> c -> o;
}}"""


def render() -> None:
    cfg = R.system_config()
    stats = R.read_json("dataset_stats") or {}
    kb = stats.get("knowledge_base", {})
    metrics = R.read_csv("retrieval_metrics")

    st.markdown(ui.page_header(
        "🧠 System Architecture", "From catalog PDF to cited answer",
        "UniGuide AI combines classic information retrieval, transformer embeddings, retrieval-augmented "
        "generation with Gemini, and an autonomous agent that decides when it has enough evidence."),
        unsafe_allow_html=True)

    st.markdown("<div class='ug-section-title'>1 · Knowledge base</div>", unsafe_allow_html=True)
    st.markdown(flow_html([
        ("Source", "UF Undergraduate Catalog", f"{kb.get('total_pdf_pages', '?'):,} PDF pages, 2025-2026"
         if isinstance(kb.get("total_pdf_pages"), int) else "2025-2026 catalog PDF"),
        ("Selection", "Regulation pages", f"{kb.get('selected_pages', '?')} pages on admission, policies, regulations and deadlines"),
        ("Preprocessing", "Clean and chunk", f"{kb.get('chunk_size_words', '?')}-word chunks, {kb.get('chunk_overlap_words', '?')}-word overlap, kept within one page"),
        ("Knowledge base", f"{kb.get('total_chunks', '?')} chunks", f"{kb.get('total_cleaned_words', 0):,} words with document, page and section metadata"),
        ("Indexes", "Lexical + semantic", f"TF-IDF, BM25 and {cfg.get('EMBEDDING_MODEL_NAME', 'MiniLM').split('/')[-1]} vectors in FAISS"),
    ], highlight={3}), unsafe_allow_html=True)

    st.markdown("<div class='ug-section-title'>2 · Retrieval algorithms</div>", unsafe_allow_html=True)
    measured = {}
    if metrics is not None:
        at5 = metrics[metrics["k"] == 5].set_index("method")
        measured = {m: (at5.loc[m, "hit_rate_at_k"], at5.loc[m, "mrr_at_k"]) for m in at5.index}

    def measured_line(method: str) -> str:
        if method not in measured:
            return ""
        hit, mrr = measured[method]
        return f"<p style='margin-top:8px'><span class='ug-badge violet'>Hit@5 {hit:.0%}</span> <span class='ug-badge cyan'>MRR@5 {mrr:.2f}</span></p>"

    weights = cfg.get("RETRIEVAL_WEIGHTS", {})
    cards = [
        ("tfidf", "TF-IDF", "Lexical baseline: unigram and bigram term weights, English stop words removed, cosine similarity."),
        ("bm25", "BM25 (Okapi)", "Probabilistic keyword ranking that rewards rare query terms and normalises for chunk length."),
        ("dense", "Dense semantic search",
         f"{cfg.get('EMBEDDING_MODEL_NAME', 'sentence-transformers')} embeddings over {cfg.get('PASSAGE_MAX_TOKENS', '?')}-token "
         f"passages ({cfg.get('PASSAGE_OVERLAP', '?')} overlap), exact inner-product search with FAISS."),
        ("hybrid", "Hybrid (Reciprocal Rank Fusion)",
         f"Fuses the three rankings with RRF, constant k = {cfg.get('RRF_CONSTANT', '?')}, top "
         f"{cfg.get('HYBRID_CANDIDATE_K', '?')} candidates each, weights "
         f"{', '.join(f'{k} {v:g}' for k, v in weights.items()) or 'equal'}."),
    ]
    html_cards = "".join(f"<div class='ug-card'><h3>{ui.esc(t)}</h3><p>{ui.esc(d)}</p>{measured_line(m)}</div>"
                         for m, t, d in cards)
    st.markdown(f"<div class='ug-grid c4'>{html_cards}</div>", unsafe_allow_html=True)
    if measured:
        st.caption("Hit@5 and MRR@5 come from results/metrics.csv (50 answerable evaluation questions).")

    st.markdown("<div class='ug-section-title'>3 · Baseline RAG pipeline</div>", unsafe_allow_html=True)
    st.graphviz_chart(baseline_dot(), **stretch(st.graphviz_chart))

    st.markdown("<div class='ug-section-title'>4 · Agentic RAG workflow</div>", unsafe_allow_html=True)
    st.graphviz_chart(agent_dot(cfg), **stretch(st.graphviz_chart))
    methods = ", ".join(cfg.get("AGENT_AVAILABLE_METHODS", ()))
    st.markdown(f"""<div class='ug-grid c3'>
<div class='ug-card'><h3>🧭 Plans its own search</h3><p>The agent reads the question, decides whether to retrieve, ask for clarification or decline, and picks a retrieval method ({ui.esc(methods)}).</p></div>
<div class='ug-card'><h3>⚖️ Checks its evidence</h3><p>Gemini judges whether the evidence is sufficient, partial or insufficient and names what is missing. Missing pieces trigger a reformulated query and neighbour-passage expansion.</p></div>
<div class='ug-card'><h3>🛑 Knows its limits</h3><p>At most {ui.esc(cfg.get('AGENT_MAX_RETRIEVAL_ROUNDS', '?'))} retrieval rounds, {ui.esc(cfg.get('AGENT_MAX_CONTEXT_CHUNKS', '?'))} evidence chunks, {ui.esc(cfg.get('MAX_ASSESSMENT_ATTEMPTS', '?'))} assessment attempts and {ui.esc(cfg.get('MAX_API_ATTEMPTS', '?'))} API attempts per call. Every step is recorded in an execution trace.</p></div>
</div>""", unsafe_allow_html=True)

    st.markdown("<div class='ug-section-title'>5 · Grounding and reliability</div>", unsafe_allow_html=True)
    st.markdown(f"""<div class='ug-grid c2'>
<div class='ug-card'><h3>✅ Citation validation</h3><ul>
<li>Every cited source id must exist in the retrieved evidence.</li>
<li>Each quoted excerpt must appear in its original chunk.</li>
<li>Inline [S1] markers and citation objects must match; duplicates are removed.</li>
<li>Document, page and section come from trusted chunk metadata, not from the model.</li></ul></div>
<div class='ug-card'><h3>🛡️ Safe behaviour</h3><ul>
<li>Four response statuses: answered, insufficient information, clarification required, error.</li>
<li>Questions about personal records are declined instead of guessed.</li>
<li>Local checks stop empty or prompt-injection requests before any API call.</li>
<li>Answers use {ui.esc(cfg.get('GEMINI_MODEL', 'Gemini'))} with bounded retries for rate limits and server errors.</li></ul></div>
</div>""", unsafe_allow_html=True)
    st.caption("Citation validation checks that quotes are real; it does not by itself prove an answer is complete or correct. "
               "That is why answers were also graded against reference answers on the Evaluation Dashboard.")
