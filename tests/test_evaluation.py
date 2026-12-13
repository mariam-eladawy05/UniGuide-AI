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
