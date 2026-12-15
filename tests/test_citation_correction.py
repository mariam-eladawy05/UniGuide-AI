import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from src.rag import generate_verified_answer


SOURCE_MAP = {
    "S1": {
        "chunk_id": "TEST_001",
        "document": "Test Catalog",
        "page": 23,
        "section": "Test",
        "text": "Students must check their university email."
    }
}


def model_response(excerpt):
    return SimpleNamespace(
        text=json.dumps({
            "status": "ANSWERED",
            "answer": "Check university email [S1].",
            "citations": [{
                "source_id": "S1",
                "excerpt": excerpt
            }]
        })
    )


VALID = model_response(
    "Students must check their university email."
)

INVALID = model_response(
    "Students must check their personal email."
)


@patch("src.rag.generate_content_with_retry")
def test_valid_answer_needs_no_correction(mock):
    mock.return_value = VALID

    response, citations = generate_verified_answer(
        "Test prompt", SOURCE_MAP, None
    )

    assert response["status"] == "ANSWERED"
    assert len(citations) == 1
    assert mock.call_count == 1


@patch("src.rag.generate_content_with_retry")
def test_citation_correction_recovers(mock):
    mock.side_effect = [INVALID, VALID]

    response, citations = generate_verified_answer(
        "Test prompt", SOURCE_MAP, None
    )

    assert response["status"] == "ANSWERED"
    assert len(citations) == 1
    assert mock.call_count == 2

    correction = mock.call_args.kwargs["contents"]

    assert "CORRECTION REQUIRED" in correction
    assert "Test prompt" in correction


@patch("src.rag.generate_content_with_retry")
def test_citation_correction_exhaustion(mock):
    mock.return_value = INVALID

    with pytest.raises(ValueError):
        generate_verified_answer(
            "Test prompt", SOURCE_MAP, None
        )

    assert mock.call_count == 3


@patch("src.rag.generate_content_with_retry")
def test_invalid_json_recovery(mock):
    mock.side_effect = [
        SimpleNamespace(text="Invalid JSON"),
        VALID
    ]

    response, citations = generate_verified_answer(
        "Test prompt", SOURCE_MAP, None
    )

    assert response["status"] == "ANSWERED"
    assert mock.call_count == 2


@patch("src.rag.generate_content_with_retry")
def test_empty_response_recovery(mock):
    mock.side_effect = [
        SimpleNamespace(text=""),
        VALID
    ]

    response, citations = generate_verified_answer(
        "Test prompt", SOURCE_MAP, None
    )

    assert response["status"] == "ANSWERED"
    assert mock.call_count == 2


@patch("src.rag.generate_content_with_retry")
def test_api_exception_propagates(mock):
    mock.side_effect = RuntimeError("API unavailable")

    with pytest.raises(RuntimeError):
        generate_verified_answer(
            "Test prompt", SOURCE_MAP, None
        )

    assert mock.call_count == 1
