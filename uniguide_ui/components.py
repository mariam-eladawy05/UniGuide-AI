"""HTML building blocks for UniGuide AI.

Every function here is pure: it takes data and returns an HTML string, so it
can be unit tested without Streamlit. All text that comes from a pipeline,
a results file or the user is escaped before it is placed in HTML.
"""

from __future__ import annotations

import html
import re
from typing import Iterable

# --------------------------------------------------------------------------
# Status presentation (statuses from TECHNICAL_INTERFACES.md)
# --------------------------------------------------------------------------

STATUS_INFO = {
    "ANSWERED": ("ok", "✓", "Answered from the catalog"),
    "INSUFFICIENT_INFORMATION": ("info", "◌", "Not covered by the catalog sections"),
    "CLARIFICATION_REQUIRED": ("warn", "?", "Clarification needed"),
    "ERROR": ("err", "!", "Technical error"),
}

PIPELINE_LABELS = {"agentic": "Agentic RAG", "baseline": "Baseline RAG"}


def esc(value) -> str:
    """Escape any value for safe use inside HTML."""
    return html.escape("" if value is None else str(value), quote=True)


def status_badge(status: str) -> str:
    kind, icon, label = STATUS_INFO.get(status, ("info", "•", status or "Unknown"))
    return f'<span class="ug-badge {kind}">{icon} {esc(label)}</span>'


def pipeline_badge(pipeline_key: str) -> str:
    label = PIPELINE_LABELS.get(pipeline_key, pipeline_key)
    kind = "violet" if pipeline_key == "agentic" else "cyan"
    icon = "✦" if pipeline_key == "agentic" else "◆"
    return f'<span class="ug-badge {kind}">{icon} {esc(label)}</span>'


# --------------------------------------------------------------------------
# Answer text
# --------------------------------------------------------------------------

_CITE_MARK = re.compile(r"\[(S\d+)\]")


def answer_html(answer: str) -> str:
    """Escape the answer, keep paragraphs, and turn [S1] markers into small chips."""
    text = esc(answer or "No answer was returned.")
    text = _CITE_MARK.sub(lambda m: f'<span class="ug-cite-ref">{m.group(1)[1:]}</span>', text)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    body = "".join(f"<p>{p.replace(chr(10), '<br>')}</p>" for p in paragraphs)
    return f'<div class="ug-answer">{body}</div>'


def user_bubble(question: str) -> str:
    return f'<div class="ug-user-bubble">{esc(question)}</div>'


# --------------------------------------------------------------------------
# Citations
# --------------------------------------------------------------------------


def _citation_number(citation: dict, position: int) -> str:
    source_id = str(citation.get("source_id") or "")
    return source_id[1:] if re.fullmatch(r"S\d+", source_id) else str(position)


def citation_cards_html(citations: Iterable[dict]) -> str:
    """One card per validated citation, each with an expandable source excerpt."""
    cards = []
    for position, c in enumerate(citations or [], start=1):
        number = _citation_number(c, position)
        section = c.get("section")
        meta = f"Page {esc(c.get('page', '?'))}"
        if c.get("chunk_id"):
            meta += f" · <span class='ug-mono'>{esc(c['chunk_id'])}</span>"
        excerpt = c.get("excerpt")
        details = (
            f"<details><summary>Show source excerpt</summary><blockquote>{esc(excerpt)}</blockquote></details>"
            if excerpt else "<div class='ug-cite-meta'>No excerpt returned.</div>"
        )
        cards.append(
            "<div class='ug-cite'>"
            f"<div class='ug-cite-top'><div class='ug-cite-num'>{esc(number)}</div>"
            f"<div><div class='ug-cite-title'>{esc(section or c.get('document') or 'Catalog source')}</div>"
            f"<div class='ug-cite-meta'>{esc(c.get('document') or '')}</div>"
            f"<div class='ug-cite-meta'>{meta}</div></div></div>"
            f"{details}</div>"
        )
    return f"<div class='ug-cites'>{''.join(cards)}</div>" if cards else ""


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------


def answer_stats(result: dict) -> list[tuple[str, str]]:
    """(value, label) pairs for one answer, using only fields the pipeline returned."""
    stats = []
    seconds = result.get("response_time_seconds")
    if isinstance(seconds, (int, float)):
        stats.append((f"{seconds:.1f} s", "Response time"))
    wall = result.get("wall_seconds")
    if isinstance(wall, (int, float)) and wall > 0:
        stats.append((f"{wall:.1f} s", "Total wait"))
    if result.get("retrieval_rounds") is not None:
        stats.append((str(result["retrieval_rounds"]), "Retrieval rounds"))
    if result.get("evidence_count") is not None:
        stats.append((str(result["evidence_count"]), "Evidence chunks"))
    citations = result.get("citations") or []
    stats.append((str(len(citations)), "Citations"))
    pages = sorted({c.get("page") for c in citations if c.get("page") is not None}, key=str)
    if pages:
        stats.append((", ".join(str(p) for p in pages), "Pages cited"))
    return stats


def stats_html(stats: list[tuple[str, str]]) -> str:
    items = "".join(
        f"<div class='ug-stat'><span class='ug-stat-v'>{esc(v)}</span><span class='ug-stat-l'>{esc(label)}</span></div>"
        for v, label in stats
    )
    return f"<div class='ug-stats'>{items}</div>"


# --------------------------------------------------------------------------
# Agent execution timeline (src/agent.py trace events)
# --------------------------------------------------------------------------


def _code(value) -> str:
    return f"<code>{esc(value)}</code>"


def describe_trace_event(event: dict) -> tuple[str, str, str, str]:
    """Turn one trace event into (icon, title, detail_html, tone).

    tone is "", "ok", "warn" or "err". Unknown actions are still shown, with
    their raw details listed, so nothing the agent did is hidden.
    """
    action = str(event.get("action", "UNKNOWN"))
    d = event.get("details") or {}
    if action == "LOCAL_VALIDATION":
        ok = bool(d.get("valid"))
        return ("🛡️", "Request validated" if ok else "Request stopped by local checks",
                f"Local safety and format checks · status {_code(d.get('status'))}", "ok" if ok else "warn")
    if action == "REQUEST_ANALYSIS":
        parts = [f"Decision {_code(d.get('action'))}"]
        if d.get("method"):
            parts.append(f"method {_code(d.get('method'))}")
        if d.get("search_query"):
            parts.append(f"query “{esc(d.get('search_query'))}”")
        detail = " · ".join(parts)
        if d.get("reason"):
            detail += f"<br>{esc(d.get('reason'))}"
        return ("🧭", "Request analysed", detail, "")
    if action == "RETRIEVAL":
        detail = (f"{_code(d.get('method'))} search for “{esc(d.get('query'))}”<br>"
                  f"{esc(d.get('retrieved_chunks'))} chunks retrieved · {esc(d.get('new_unique_chunks'))} new · "
                  f"{esc(d.get('total_evidence'))} in evidence")
        return ("🔎", f"Retrieval round {esc(d.get('round', '?'))}", detail, "")
    if action == "NEIGHBOR_EXPANSION":
        return ("🧩", "Context expanded with neighbouring passages",
                f"{esc(d.get('added_neighbors'))} added of {esc(d.get('candidate_neighbors'))} candidates · "
                f"{esc(d.get('total_evidence'))} in evidence", "")
    if action == "EVIDENCE_ASSESSMENT":
        verdict = str(d.get("assessment", "?"))
        tone = {"SUFFICIENT": "ok", "PARTIAL": "warn", "INSUFFICIENT": "warn"}.get(verdict, "")
        detail = f"Verdict {_code(verdict)}"
        if d.get("reason"):
            detail += f"<br>{esc(d.get('reason'))}"
        missing = d.get("missing_information")
        if missing:
            missing_text = ", ".join(map(str, missing)) if isinstance(missing, (list, tuple)) else str(missing)
            detail += f"<br>Missing: {esc(missing_text)}"
        return ("⚖️", f"Evidence assessed (round {esc(d.get('round', '?'))})", detail, tone)
    if action == "QUERY_REFORMULATION":
        return ("✍️", "Query reformulated",
                f"Next search {_code(d.get('next_method'))} for “{esc(d.get('next_query'))}”", "")
    if action == "DUPLICATE_QUERY_STOP":
        return ("⏹️", "Stopped a repeated search", f"{_code(d.get('method'))} “{esc(d.get('query'))}”", "warn")
    if action == "CONTEXT_LIMIT_REACHED":
        return ("📦", "Evidence limit reached", "The agent stopped adding evidence at its context limit.", "warn")
    if action == "RETRIEVAL_LIMIT_REACHED":
        return ("⏱️", "Retrieval round limit reached", "The agent used its maximum number of retrieval rounds.", "warn")
    if action == "ASSESSMENT_RETRIES_EXHAUSTED":
        return ("⚠️", "Evidence assessment failed",
                f"No valid assessment after {esc(d.get('attempts'))} attempts", "err")
    if action == "FINAL_EVIDENCE_DECISION":
        return ("📚", "Final evidence decision",
                f"Verdict {_code(d.get('assessment'))} · {esc(d.get('evidence_count'))} evidence chunks", "")
    if action == "ANSWER_GENERATION_AND_VALIDATION":
        return ("✨", "Answer generated and citations validated",
                f"Status {_code(d.get('status'))} · {esc(d.get('validated_citations'))} validated citations", "ok")
    if action == "EXECUTION_ERROR":
        return ("⛔", "Execution error", f"Error type {_code(d.get('error_type'))}", "err")
    if action == "FINAL_RESPONSE":
        status = str(d.get("status", ""))
        tone = "ok" if status == "ANSWERED" else ("err" if status == "ERROR" else "warn")
        return ("🏁", "Final response",
                f"Status {_code(status)} · {esc(d.get('retrieval_rounds'))} retrieval rounds · "
                f"{esc(d.get('evidence_count'))} evidence chunks", tone)
    raw = " · ".join(f"{esc(k)} {_code(v)}" for k, v in d.items())
    return ("•", action.replace("_", " ").title(), raw, "")


def timeline_html(trace: list[dict]) -> str:
    steps = []
    for event in trace or []:
        icon, title, detail, tone = describe_trace_event(event)
        steps.append(
            f"<div class='ug-step {tone}'><div class='ug-step-icon'>{icon}</div><div class='ug-step-body'>"
            f"<div class='ug-step-title'>{title}<small>step {esc(event.get('step', ''))}</small></div>"
            f"<div class='ug-step-detail'>{detail}</div></div></div>"
        )
    return f"<div class='ug-timeline'>{''.join(steps)}</div>"


BASELINE_TOOL_STEPS = {
    "hybrid_retrieval": ("🔎", "Hybrid retrieval", "TF-IDF, BM25 and dense search fused with Reciprocal Rank Fusion"),
    "context_construction": ("🧱", "Evidence context built", "Retrieved chunks numbered as sources S1, S2, ..."),
    "gemini_generation": ("✨", "Answer generated", "Gemini writes a structured JSON answer from the evidence"),
    "json_parsing": ("🧾", "Response parsed", "The JSON answer and status are read"),
    "citation_validation": ("✅", "Citations validated", "Each quoted excerpt is checked against its source chunk"),
}


def tools_timeline_html(tools_used: list[str], status: str) -> str:
    """Timeline for the baseline pipeline, which reports the steps it ran in tools_used."""
    trace = []
    for i, tool in enumerate(tools_used or [], start=1):
        icon, title, detail = BASELINE_TOOL_STEPS.get(tool, ("•", str(tool).replace("_", " ").title(), ""))
        trace.append((i, icon, title, esc(detail), ""))
    if status:
        tone = "ok" if status == "ANSWERED" else ("err" if status == "ERROR" else "warn")
        trace.append((len(trace) + 1, "🏁", "Final response", f"Status {_code(status)}", tone))
    steps = "".join(
        f"<div class='ug-step {tone}'><div class='ug-step-icon'>{icon}</div><div class='ug-step-body'>"
        f"<div class='ug-step-title'>{esc(title)}<small>step {i}</small></div>"
        f"<div class='ug-step-detail'>{detail}</div></div></div>"
        for i, icon, title, detail, tone in trace
    )
    return f"<div class='ug-timeline'>{steps}</div>"


# --------------------------------------------------------------------------
# General blocks
# --------------------------------------------------------------------------


def notice_html(kind: str, title: str, text: str, icon: str | None = None) -> str:
    icon = icon or {"err": "⛔", "warn": "⚠️", "info": "ℹ️"}.get(kind, "ℹ️")
    return (f"<div class='ug-notice {kind}'><div class='ug-n-icon'>{icon}</div><div>"
            f"<div class='ug-n-title'>{esc(title)}</div><div class='ug-n-text'>{esc(text)}</div></div></div>")


def page_header(eyebrow: str, title: str, subtitle: str) -> str:
    return (f"<div class='ug-page-head'><span class='ug-eyebrow'>{esc(eyebrow)}</span>"
            f"<h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>")


def kpi_card(label: str, value: str, sub_html: str = "") -> str:
    return (f"<div class='ug-card ug-kpi'><div class='ug-kpi-label'>{esc(label)}</div>"
            f"<div class='ug-kpi-value'>{esc(value)}</div><div class='ug-kpi-sub'>{sub_html}</div></div>")


def loading_html(pipeline_key: str) -> str:
    steps = ("Validating · analysing the request · searching the catalog · assessing evidence · writing a cited answer"
             if pipeline_key == "agentic" else
             "Hybrid search · building the evidence context · writing a cited answer · validating citations")
    label = PIPELINE_LABELS.get(pipeline_key, pipeline_key)
    return (f"<div class='ug-loading'><div class='ug-orb'></div><div>"
            f"<div class='ug-loading-title'>{esc(label)} is working <span class='ug-typing'><span></span><span></span><span></span></span></div>"
            f"<div class='ug-loading-steps'>{esc(steps)}</div></div></div>")
