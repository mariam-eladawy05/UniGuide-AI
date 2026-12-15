"""
Tests for the Streamlit app (app.py and the uniguide_ui package).

These tests never call Gemini and never load the retrieval models. Where an
answer is needed, a clearly labelled TEST STUB stands in for the pipeline;
nothing in this file is a real UniGuide answer or result. The results loader
tests read the real files in results/ and only check their shape.

Run from the repository root:
    python -m pytest tests/test_app_ui.py -q
"""

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uniguide_ui import backend, history  # noqa: E402
from uniguide_ui import components as ui  # noqa: E402
from uniguide_ui import results as R  # noqa: E402

APP = str(ROOT / "app.py")


# ---------------------------------------------------------------------------
# A test stub for the pipelines. It is only ever used inside these tests.
# ---------------------------------------------------------------------------

STUB_ANSWER = "TEST STUB ANSWER, not a real UniGuide answer [S1]."


def stub_pipeline(question):
    return {
        "question": question,
        "answer": STUB_ANSWER,
        "status": "ANSWERED",
        "citations": [{"source_id": "S1", "chunk_id": "test_chunk_1", "document": "Test document",
                       "page": 7, "section": "Test section", "excerpt": "Test excerpt."}],
        "tools_used": ["hybrid_retrieval"],
        "response_time_seconds": 0.01,
        "retrieval_rounds": 1,
        "evidence_count": 3,
        "trace": [
            {"step": 1, "action": "LOCAL_VALIDATION", "details": {"valid": True, "status": "OK"}},
            {"step": 2, "action": "FINAL_RESPONSE",
             "details": {"status": "ANSWERED", "retrieval_rounds": 1, "evidence_count": 3}},
        ],
    }


@pytest.fixture(autouse=True)
def isolated_history(tmp_path, monkeypatch):
    """Keep every test's chat history in a temporary file."""
    path = tmp_path / "conversations.json"
    monkeypatch.setenv("UNIGUIDE_HISTORY_PATH", str(path))
    return path


@pytest.fixture
def with_stub(monkeypatch):
    monkeypatch.setattr(backend, "api_key_present", lambda: True)
    monkeypatch.setattr(backend, "load_pipeline", lambda module, fn: stub_pipeline)


# ---------------------------------------------------------------------------
# HTML building blocks
# ---------------------------------------------------------------------------

def test_answer_html_escapes_and_marks_citations():
    html = ui.answer_html("<script>x</script> See the rule [S1].\n\nSecond paragraph.")
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert "[S1]" not in html and "ug-cite-ref" in html
    assert html.count("<p") == 2


def test_citation_cards_escape_excerpt_and_show_page():
    html = ui.citation_cards_html([{"source_id": "S1", "document": "Doc <b>", "page": 12,
                                    "section": "Sec", "excerpt": "<img src=x>"}])
    assert "<img" not in html
    assert "page 12" in html.lower() or "p. 12" in html or "12" in html
    assert html.count("<div class='ug-cite'>") == 1
    assert ui.citation_cards_html([]) == ""


def test_answer_stats_uses_only_returned_fields():
    stats = dict((label, value) for value, label in ui.answer_stats(stub_pipeline("q")))
    assert stats["Retrieval rounds"] == "1"
    assert stats["Evidence chunks"] == "3"
    assert stats["Citations"] == "1"
    assert stats["Pages cited"] == "7"
    baseline = dict((label, value) for value, label in ui.answer_stats({"citations": []}))
    assert "Retrieval rounds" not in baseline and "Response time" not in baseline
    assert baseline["Citations"] == "0"


@pytest.mark.parametrize("action", [
    "LOCAL_VALIDATION", "REQUEST_ANALYSIS", "RETRIEVAL", "NEIGHBOR_EXPANSION", "EVIDENCE_ASSESSMENT",
    "QUERY_REFORMULATION", "DUPLICATE_QUERY_STOP", "CONTEXT_LIMIT_REACHED", "RETRIEVAL_LIMIT_REACHED",
    "ASSESSMENT_RETRIES_EXHAUSTED", "FINAL_EVIDENCE_DECISION", "ANSWER_GENERATION_AND_VALIDATION",
    "EXECUTION_ERROR", "FINAL_RESPONSE"])
def test_every_agent_action_has_a_readable_step(action):
    icon, title, detail, tone = ui.describe_trace_event({"step": 1, "action": action, "details": {}})
    assert title and title != action
    assert tone in {"", "ok", "warn", "err"}


def test_unknown_trace_action_still_shows_its_details():
    _, title, detail, _ = ui.describe_trace_event(
        {"action": "SOMETHING_NEW", "details": {"note": "<b>raw</b>"}})
    assert title == "Something New"
    assert "note" in detail and "<b>raw" not in detail


def test_timeline_has_one_item_per_event():
    html = ui.timeline_html(stub_pipeline("q")["trace"])
    assert "Request validated" in html and "Final response" in html


# ---------------------------------------------------------------------------
# Conversation history
# ---------------------------------------------------------------------------

def test_titles_are_trimmed():
    assert history.make_title("  short   question ") == "short question"
    long = history.make_title("x" * 200)
    assert len(long) == history.MAX_TITLE and long.endswith("…")


def test_history_round_trip(isolated_history):
    conv = history.new_conversation(now="2026-01-01T00:00:00+00:00")
    history.add_turn(conv, "First question?", "agentic", stub_pipeline("First question?"),
                     now="2026-01-01T00:01:00+00:00")
    history.save_history({conv["id"]: conv})
    loaded = history.load_history()
    assert list(loaded) == [conv["id"]]
    turn = loaded[conv["id"]]["turns"][0]
    assert loaded[conv["id"]]["title"] == "First question?"
    assert turn["pipeline"] == "agentic" and turn["result"]["answer"] == STUB_ANSWER
    assert json.loads(isolated_history.read_text())  # valid JSON on disk


def test_history_tolerates_a_broken_file(isolated_history):
    isolated_history.write_text("{not json")
    assert history.load_history() == {}


def test_sorted_conversations_skips_empty_and_orders_newest_first():
    old = history.new_conversation(now="2026-01-01T00:00:00+00:00")
    new = history.new_conversation(now="2026-01-02T00:00:00+00:00")
    empty = history.new_conversation(now="2026-01-03T00:00:00+00:00")
    history.add_turn(old, "old", "baseline", {}, now="2026-01-01T00:00:00+00:00")
    history.add_turn(new, "new", "agentic", {}, now="2026-01-02T00:00:00+00:00")
    ordered = history.sorted_conversations({c["id"]: c for c in (old, new, empty)})
    assert [c["title"] for c in ordered] == ["new", "old"]


# ---------------------------------------------------------------------------
# Backend wrapper (no real pipeline is called)
# ---------------------------------------------------------------------------

def test_get_answer_without_key_returns_friendly_error(monkeypatch):
    monkeypatch.setattr(backend, "api_key_present", lambda: False)
    result = backend.get_answer("Any question?", "agentic")
    assert result["status"] == "ERROR"
    assert result["app_error"]["title"] == "Gemini API key not found"


def test_get_answer_reports_load_failure(monkeypatch):
    def broken(module, fn):
        raise ImportError("TEST: module missing")
    monkeypatch.setattr(backend, "api_key_present", lambda: True)
    monkeypatch.setattr(backend, "load_pipeline", broken)
    result = backend.get_answer("Any question?", "baseline")
    assert result["status"] == "ERROR"
    assert "TEST" not in result["answer"]  # exception details stay in the log


def test_get_answer_catches_pipeline_exceptions(monkeypatch):
    def raising(question):
        raise RuntimeError("TEST failure")
    monkeypatch.setattr(backend, "api_key_present", lambda: True)
    monkeypatch.setattr(backend, "load_pipeline", lambda module, fn: raising)
    assert backend.get_answer("q", "agentic")["status"] == "ERROR"


def test_get_answer_passes_the_pipeline_result_through(with_stub):
    result = backend.get_answer("q", "agentic")
    assert result["answer"] == STUB_ANSWER
    assert result["wall_seconds"] >= 0


def test_pipelines_point_at_the_real_modules():
    assert backend.PIPELINES["agentic"][1:] == ("src.agent", "agent_answer_question")
    assert backend.PIPELINES["baseline"][1:] == ("src.rag", "answer_question")


# ---------------------------------------------------------------------------
# Results loaders (real files, shape only)
# ---------------------------------------------------------------------------

def test_missing_results_file_returns_none(monkeypatch, tmp_path):
    monkeypatch.setitem(R.FILES, "retrieval_metrics", tmp_path / "missing.csv")
    assert R.read_csv("retrieval_metrics") is None


def test_parse_list():
    assert R.parse_list('["a", "b"]') == ["a", "b"]
    assert R.parse_list("not json") == []
    assert R.parse_list(None) == []


@pytest.mark.skipif(not R.FILES["retrieval_metrics"].exists(), reason="results/metrics.csv not generated yet")
def test_best_retrieval_reads_metrics_csv():
    best = R.best_retrieval(R.read_csv("retrieval_metrics"))
    assert best is not None and 0 <= best["value"] <= 1 and best["k"] == 5


def test_system_config_reads_real_constants():
    config = R.system_config()
    assert config.get("EMBEDDING_MODEL_NAME")
    assert isinstance(config.get("AGENT_MAX_RETRIEVAL_ROUNDS"), int)
    assert isinstance(config.get("GEMINI_MODEL"), str)


# ---------------------------------------------------------------------------
# The app itself, driven headlessly
# ---------------------------------------------------------------------------

from streamlit.testing.v1 import AppTest  # noqa: E402


def run_app(timeout=60):
    at = AppTest.from_file(APP, default_timeout=timeout)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def all_markdown(at):
    return "\n".join(m.value for m in at.markdown)


@pytest.mark.parametrize("page,expected", [
    ("advisor", "AI academic advisor"),
    ("dashboard", "How well UniGuide AI performs"),
    ("architecture", "From catalog PDF to cited answer"),
    ("about", "UniGuide AI"),
])
def test_every_page_renders_without_errors(page, expected, monkeypatch):
    monkeypatch.setattr(backend, "api_key_present", lambda: False)
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["ug_page"] = page
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert expected in all_markdown(at)


def test_sidebar_navigation_switches_page(monkeypatch):
    monkeypatch.setattr(backend, "api_key_present", lambda: False)
    at = run_app()
    next(b for b in at.sidebar.button if b.label.endswith("Evaluation Dashboard")).click().run()
    assert at.session_state["ug_page"] == "dashboard"
    assert "How well UniGuide AI performs" in all_markdown(at)


def test_missing_key_answer_is_a_clear_error_not_a_fake_answer(monkeypatch):
    monkeypatch.setattr(backend, "api_key_present", lambda: False)
    at = run_app()
    at.chat_input[0].set_value("Is Early Action binding?").run()
    conv = at.session_state["ug_conversations"][at.session_state["ug_current"]]
    assert conv["turns"][-1]["result"]["status"] == "ERROR"
    assert "Gemini API key not found" in all_markdown(at)


def test_answer_survives_reruns(with_stub):
    """The old app drew the answer only inside `if st.button(...)`, so any other
    widget change wiped it. Now answers live in session state."""
    at = run_app()
    at.chat_input[0].set_value("What is good academic standing?").run()
    assert STUB_ANSWER.split(" [")[0] in all_markdown(at)
    # Switch pipeline (a rerun that used to clear the answer).
    at.radio(key="ug_pipeline").set_value("baseline").run()
    assert not at.exception
    assert STUB_ANSWER.split(" [")[0] in all_markdown(at)
    assert all_markdown(at).count("<div class='ug-cite'>") == 1
    # Visit another page and come back.
    next(b for b in at.sidebar.button if b.label.endswith("System Architecture")).click().run()
    next(b for b in at.sidebar.button if b.label.endswith("AI Academic Advisor")).click().run()
    assert STUB_ANSWER.split(" [")[0] in all_markdown(at)


def test_new_conversation_and_reopen_from_history(with_stub, isolated_history):
    at = run_app()
    at.chat_input[0].set_value("First conversation question").run()
    first_id = at.session_state["ug_current"]
    next(b for b in at.sidebar.button if "New conversation" in b.label).click().run()
    assert at.session_state["ug_current"] != first_id
    assert "AI academic advisor" in all_markdown(at)
    # The first conversation is saved to disk and listed in the sidebar.
    saved = json.loads(isolated_history.read_text())
    assert first_id in [c["id"] for c in saved]
    next(b for b in at.sidebar.button if "First conversation question" in b.label).click().run()
    assert at.session_state["ug_current"] == first_id
    assert STUB_ANSWER.split(" [")[0] in all_markdown(at)


def test_suggestion_card_asks_its_question(with_stub):
    at = run_app()
    main_buttons = [b for b in at.button if b not in at.sidebar.button]
    assert main_buttons, "expected suggested question cards on the welcome page"
    main_buttons[0].click().run()
    conv = at.session_state["ug_conversations"][at.session_state["ug_current"]]
    assert len(conv["turns"]) == 1
    assert conv["turns"][0]["result"]["answer"] == STUB_ANSWER


def test_history_reloads_in_a_new_session(with_stub):
    at = run_app()
    at.chat_input[0].set_value("Persisted question").run()
    conv_id = at.session_state["ug_current"]
    again = run_app()
    assert conv_id in again.session_state["ug_conversations"]
