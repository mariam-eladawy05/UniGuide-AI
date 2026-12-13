"""
Tests for src/evaluation.py.

ALL DATA HERE IS MOCK. Page numbers are made up and small enough to check
by hand. Nothing in this file is a real UniGuide result.

Run from the repository root:
    python -m pytest tests/test_evaluation.py -q
"""

import os
import sys

import pytest

# Let "from src.evaluation import ..." work when pytest runs from the repo root.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.evaluation import (  # noqa: E402
    abstention_accuracy,
    dedupe_pages,
    evaluate_generation,
    evaluate_retrieval,
    extract_pages,
    load_questions,
    parse_answerable,
    hit_rate_at_k,
    is_answerable,
    mean_reciprocal_rank,
    parse_relevant_pages,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    summarize_generation,
    timed_call,
    top_k_unique,
)

# MOCK example used by several tests.
# Retrieved chunks come from pages 5, 5, 9, 2, 7 (page 5 appears twice).
# After de-duplication the ranked pages are [5, 9, 2, 7].
# The relevant pages are {9, 7, 30}.
MOCK_RETRIEVED = [5, 5, 9, 2, 7]
MOCK_RELEVANT = [9, 7, 30]


def test_dedupe_keeps_first_rank_order():
    assert dedupe_pages(MOCK_RETRIEVED) == [5, 9, 2, 7]
    assert top_k_unique(MOCK_RETRIEVED, 2) == [5, 9]


def test_precision_divides_by_k():
    # Top 1 = [5] -> 0 hits / 1
    assert precision_at_k(MOCK_RETRIEVED, MOCK_RELEVANT, 1) == 0.0
    # Top 3 = [5, 9, 2] -> 1 hit / 3
    assert precision_at_k(MOCK_RETRIEVED, MOCK_RELEVANT, 3) == pytest.approx(1 / 3)
    # Top 5 = [5, 9, 2, 7] (only 4 unique) -> 2 hits / 5, NOT / 4
    assert precision_at_k(MOCK_RETRIEVED, MOCK_RELEVANT, 5) == pytest.approx(2 / 5)


def test_duplicates_do_not_count_twice():
    # Page 9 retrieved three times is still one hit.
    assert precision_at_k([9, 9, 9], [9], 3) == pytest.approx(1 / 3)


def test_recall_divides_by_number_of_relevant_pages():
    assert recall_at_k(MOCK_RETRIEVED, MOCK_RELEVANT, 1) == 0.0
    assert recall_at_k(MOCK_RETRIEVED, MOCK_RELEVANT, 3) == pytest.approx(1 / 3)
    assert recall_at_k(MOCK_RETRIEVED, MOCK_RELEVANT, 5) == pytest.approx(2 / 3)


def test_hit_rate():
    assert hit_rate_at_k(MOCK_RETRIEVED, MOCK_RELEVANT, 1) == 0.0
    assert hit_rate_at_k(MOCK_RETRIEVED, MOCK_RELEVANT, 3) == 1.0


def test_reciprocal_rank_and_mrr():
    # First relevant page (9) is at unique rank 2 -> 1/2
    assert reciprocal_rank(MOCK_RETRIEVED, MOCK_RELEVANT) == 0.5
    # With only the top 1 page, nothing relevant -> 0
    assert reciprocal_rank(MOCK_RETRIEVED, MOCK_RELEVANT, k=1) == 0.0
    # MRR over two mock questions: (1/2 + 1/1) / 2 = 0.75
    runs = [(MOCK_RETRIEVED, MOCK_RELEVANT), ([3, 4], [3])]
    assert mean_reciprocal_rank(runs) == pytest.approx(0.75)


def test_no_relevant_page_found_scores_zero():
    assert precision_at_k([1, 2, 3], [99], 3) == 0.0
    assert recall_at_k([1, 2, 3], [99], 3) == 0.0
    assert reciprocal_rank([1, 2, 3], [99]) == 0.0


def test_invalid_k_raises():
    with pytest.raises(ValueError):
        precision_at_k([1], [1], 0)


def test_parse_relevant_pages_from_csv_text():
    assert parse_relevant_pages("[12, 13]") == [12, 13]
    assert parse_relevant_pages("[]") == []
    assert parse_relevant_pages("") == []
    assert parse_relevant_pages(None) == []
    assert parse_relevant_pages("7") == [7]


# ---- Unanswerable questions are tested separately ----

def test_unanswerable_question_is_detected():
    assert is_answerable(parse_relevant_pages("[]")) is False
    assert is_answerable(parse_relevant_pages("[4]")) is True


def test_recall_refuses_unanswerable_question():
    # Recall has no meaning without relevant pages, so it must not return 0 silently.
    with pytest.raises(ValueError):
        recall_at_k([1, 2], [], 3)


def test_abstention_accuracy():
    # MOCK: 4 unanswerable questions, system declined on 3 of them -> 0.75
    assert abstention_accuracy([True, True, False, True]) == 0.75


def mock_questions():
    """MOCK question table with the parsed columns load_questions() adds."""
    pd = pytest.importorskip("pandas")
    return pd.DataFrame({
        "question_id": ["M1", "M2"],
        "question": ["mock answerable", "mock unanswerable"],
        "reference_answer": ["mock", "mock"],
        "category": ["direct", "unanswerable"],
        "relevant_pages_list": [[2], []],
        "answerable_flag": [True, False],
    })


def test_unanswerable_questions_excluded_from_retrieval_metrics():
    calls = []

    def mock_retrieve(question, method, k):
        calls.append(k)
        # MOCK chunks: page 2 twice, then page 8
        return [{"page": 2}, {"page": 2}, {"page": 8}]

    summary, per_question = evaluate_retrieval(
        mock_questions(), mock_retrieve, methods=["mock"], ks=[1, 3], candidate_k=10)
    # Only the answerable question was scored, with one call asking for 10 chunks.
    assert set(per_question["question_id"]) == {"M1"}
    assert calls == [10]
    k1 = summary[summary["k"] == 1].iloc[0]
    k3 = summary[summary["k"] == 3].iloc[0]
    assert k1["precision_at_k"] == 1.0
    assert k3["precision_at_k"] == pytest.approx(1 / 3)  # unique pages [2, 8], 1 hit / 3
    assert k1["n_questions"] == 1


def test_retrieval_errors_are_recorded_not_hidden():
    def broken_retrieve(question, method, k):
        raise RuntimeError("mock failure")

    summary, _ = evaluate_retrieval(mock_questions(), broken_retrieve, methods=["mock"], ks=[1])
    assert summary.iloc[0]["n_errors"] == 1
    assert summary.iloc[0]["hit_rate_at_k"] == 0.0


def test_parse_answerable():
    assert parse_answerable("true") is True
    assert parse_answerable("False") is False
    assert parse_answerable(True) is True
    with pytest.raises(ValueError):
        parse_answerable("maybe")


def test_load_questions_checks_consistency(tmp_path):
    pytest.importorskip("pandas")
    header = "question_id,question,reference_answer,relevant_pages,category,answerable\n"
    good = tmp_path / "good.csv"
    good.write_text(header + 'M1,mock q,mock a,"[3, 4]",direct,true\n'
                             "M2,mock q2,mock a2,[],unanswerable,false\n")
    df = load_questions(str(good))
    assert df["relevant_pages_list"].tolist() == [[3, 4], []]
    assert df["answerable_flag"].tolist() == [True, False]

    bad = tmp_path / "bad.csv"  # says answerable but has no pages
    bad.write_text(header + "M3,mock q,mock a,[],direct,true\n")
    with pytest.raises(ValueError):
        load_questions(str(bad))


def test_generation_scoring_with_mock_pipeline():
    # MOCK pipeline: answers the answerable question citing page 2,
    # and abstains on the unanswerable one.
    def mock_answer(question):
        if question == "mock answerable":
            return {"answer": "[MOCK]", "status": "ANSWERED",
                    "citations": [{"page": 2, "excerpt": "mock"}], "tools_used": [],
                    "response_time_seconds": 1.0}
        return {"answer": "[MOCK]", "status": "INSUFFICIENT_INFORMATION",
                "citations": [], "tools_used": [], "response_time_seconds": 3.0}

    results = evaluate_generation(mock_questions(), mock_answer, "mock")
    summary = summarize_generation(results).iloc[0]
    assert summary["citation_page_match"] == 1.0
    assert summary["abstention_accuracy"] == 1.0
    assert summary["technical_errors"] == 0
    assert summary["mean_response_seconds"] == 2.0
    # Answer correctness is graded by hand, so it starts empty.
    assert results["answer_correct"].isna().all()


def test_technical_error_is_not_counted_as_abstention():
    def failing_answer(question):
        return {"answer": "", "status": "ERROR", "citations": [], "tools_used": [],
                "response_time_seconds": 0.5}

    results = evaluate_generation(mock_questions(), failing_answer, "mock")
    summary = summarize_generation(results).iloc[0]
    assert summary["technical_errors"] == 2
    # No valid abstention attempt was made, so the rate is undefined, not 0 or 1.
    assert summary["abstention_accuracy"] != summary["abstention_accuracy"]  # NaN


# ---- Helpers ----

def test_extract_pages_accepts_common_shapes():
    assert extract_pages([3, 4]) == [3, 4]
    assert extract_pages([{"page": 3}, {"page_number": 4}]) == [3, 4]
    assert extract_pages({"results": [{"page": 5}]}) == [5]


def test_timed_call_returns_result_and_time():
    result, seconds = timed_call(lambda x: x * 2, 21)
    assert result == 42
    assert seconds >= 0


# ---- Generation run: checkpointing, error kinds, grading (ALL MOCK) ----

from src.evaluation import (  # noqa: E402
    GeminiCallCounter,
    apply_grades,
    classify_error,
    grade_template,
    load_generation_results,
    run_generation_with_checkpoint,
    token_f1,
)


def three_mock_questions():
    pd = pytest.importorskip("pandas")
    return pd.DataFrame({
        "question_id": ["M1", "M2", "M3"],
        "question": ["mock q1", "mock q2", "mock q3"],
        "reference_answer": ["mock gpa of 2.0 required", "mock", "mock"],
        "category": ["direct", "direct", "unanswerable"],
        "relevant_pages_list": [[2], [5], []],
        "answerable_flag": [True, True, False],
    })


class MockApiError(Exception):
    def __init__(self, code):
        super().__init__(f"mock API error {code}")
        self.code = code


class MockClient:
    """MOCK Gemini client: raises the queued error codes, else returns 'ok'."""

    def __init__(self, fail_codes=()):
        self.fail_codes = list(fail_codes)
        self.models = type("Models", (), {})()
        self.models.generate_content = self._generate

    def _generate(self, **kwargs):
        if self.fail_codes:
            raise MockApiError(self.fail_codes.pop(0))
        return "ok"


def mock_pipeline(client):
    """MOCK pipeline in the lead's style: it swallows API errors into status ERROR."""
    def answer(question):
        try:
            client.models.generate_content(contents=question)
        except Exception:
            return {"answer": "mock error", "status": "ERROR", "citations": []}
        if question == "mock q3":
            return {"answer": "mock decline", "status": "INSUFFICIENT_INFORMATION", "citations": []}
        return {"answer": "mock gpa 2.0 [S1]", "status": "ANSWERED",
                "citations": [{"page": 2, "chunk_id": "c1"}], "response_time_seconds": 6.0}
    return answer


def test_token_f1():
    assert token_f1("A GPA of 2.0 is required [S1]", "2.0 GPA required") == 1.0
    assert token_f1("", "anything") == 0.0
    assert 0 < token_f1("mock gpa 2.0", "mock gpa of 3.0 required") < 1


def test_classify_error():
    assert classify_error("ANSWERED", [429]) == ""  # a retry that then worked is not an error
    assert classify_error("ERROR", [429, 429]) == "api_quota"
    assert classify_error("ERROR", [503]) == "api_server"
    assert classify_error("ERROR", ["ConnectionError"]) == "api_other"
    assert classify_error("ERROR", []) == "pipeline"


def test_counter_counts_calls_and_codes():
    client = MockClient(fail_codes=[429])
    counter = GeminiCallCounter().wrap(client)
    GeminiCallCounter().wrap(client)  # wrapping twice must not double count
    counter = GeminiCallCounter().wrap(client)
    with pytest.raises(MockApiError):
        client.models.generate_content(contents="x")
    client.models.generate_content(contents="x")
    assert counter.calls == 2
    assert counter.error_codes == [429]


def test_checkpoint_resumes_and_retries_api_failures(tmp_path):
    path = str(tmp_path / "gen.csv")
    questions = three_mock_questions()
    client = MockClient()
    counter = GeminiCallCounter().wrap(client)

    # First run stops after one question (as if interrupted).
    df, info = run_generation_with_checkpoint(questions, mock_pipeline(client), "mock",
                                              path, counter=counter, limit=1, log=lambda m: None)
    assert info["attempted"] == 1 and info["remaining"] == 2
    assert os.path.exists(path)

    # Second run: question M2 hits a server error, M3 abstains.
    client.fail_codes = [503]
    df, info = run_generation_with_checkpoint(questions, mock_pipeline(client), "mock",
                                              path, counter=counter, log=lambda m: None)
    assert info["attempted"] == 2
    saved = load_generation_results(path)
    assert saved.set_index("question_id").loc["M2", "error_kind"] == "api_server"
    assert info["remaining"] == 1

    # Third run retries only M2, which now works.
    seen = []
    df, info = run_generation_with_checkpoint(questions, mock_pipeline(client), "mock", path,
                                              counter=counter, log=seen.append)
    assert info["attempted"] == 1 and info["remaining"] == 0
    saved = load_generation_results(path).set_index("question_id")
    assert list(saved.index) == ["M1", "M2", "M3"]
    assert saved.loc["M2", "status"] == "ANSWERED"
    assert saved.loc["M3", "abstained_correctly"] is True
    assert saved.loc["M1", "api_calls"] == 1
    assert saved.loc["M1", "seconds_excluding_builtin_pauses"] == pytest.approx(1.0)


def test_checkpoint_stops_on_repeated_quota_errors(tmp_path):
    path = str(tmp_path / "gen.csv")
    client = MockClient(fail_codes=[429, 429, 429])
    counter = GeminiCallCounter().wrap(client)
    df, info = run_generation_with_checkpoint(three_mock_questions(), mock_pipeline(client),
                                              "mock", path, counter=counter,
                                              stop_after_quota_errors=2, log=lambda m: None)
    assert info["stopped_for_quota"] is True
    assert info["attempted"] == 2  # M3 was never sent
    assert set(load_generation_results(path)["error_kind"]) == {"api_quota"}


def test_grades_attach_only_to_the_graded_answer(tmp_path):
    pd = pytest.importorskip("pandas")
    path = str(tmp_path / "gen.csv")
    client = MockClient()
    counter = GeminiCallCounter().wrap(client)
    run_generation_with_checkpoint(three_mock_questions(), mock_pipeline(client), "mock",
                                   path, counter=counter, log=lambda m: None)
    results = load_generation_results(path)

    template = grade_template(results)
    assert len(template) == 2  # answerable questions only
    template["answer_correct"] = [1.0, 0.5]
    template["grader"] = "mock grader"
    stale_row = template.iloc[[0]].assign(answer_fingerprint="000000000000")
    grades = pd.concat([template, stale_row.assign(question_id="M2")])
    grades = grades.drop_duplicates(["pipeline", "question_id", "answer_fingerprint"])

    merged, stale = apply_grades(results, grades)
    assert len(stale) == 1
    assert merged.set_index("question_id").loc["M2", "answer_correct"] == 0.5

    summary = summarize_generation(merged, by_category=True)
    overall = summary[summary["category"] == "all"].iloc[0]
    assert overall["answer_correctness"] == 0.75
    assert overall["end_to_end_accuracy"] == pytest.approx((1 + 0.5 + 1) / 3)
    assert overall["false_abstention_rate"] == 0.0
    assert set(summary["category"]) == {"all", "direct", "unanswerable"}

    with pytest.raises(ValueError):
        apply_grades(results, template.assign(answer_correct=0.7))
