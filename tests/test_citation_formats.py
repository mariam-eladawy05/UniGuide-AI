import pytest
from src.rag import validate_citations


@pytest.fixture
def source_map():
    return {
        "S1": {
            "chunk_id": "TEST_001",
            "document": "Test Catalog",
            "page": 23,
            "section": "Test",
            "text": "Students receive official correspondence."
        },
        "S2": {
            "chunk_id": "TEST_002",
            "document": "Test Catalog",
            "page": 24,
            "section": "Test",
            "text": "Students must check their university email."
        }
    }


def make_response(answer):
    return {
        "status": "ANSWERED",
        "answer": answer,
        "citations": [
            {
                "source_id": "S1",
                "excerpt": "Students receive official correspondence."
            },
            {
                "source_id": "S2",
                "excerpt": "Students must check their university email."
            }
        ]
    }


@pytest.mark.parametrize("answer", [
    "Check university email [S1, S2].",
    "Check university email [S1,S2].",
    "Check university email [S1] [S2].",
    "Check university email [ S1, S2 ]."
])
def test_valid_citation_formats(source_map, answer):
    result = validate_citations(
        make_response(answer), source_map
    )
    assert len(result) == 2


def test_grouped_citation_mismatch(source_map):
    with pytest.raises(ValueError):
        validate_citations(
            make_response("Check email [S1, S3]."),
            source_map
        )


def test_grouped_citation_unknown_source(source_map):
    response = make_response("Check email [S1, S3].")
    response["citations"][1]["source_id"] = "S3"

    with pytest.raises(ValueError):
        validate_citations(response, source_map)


def test_grouped_citation_fabricated_excerpt(source_map):
    response = make_response("Check email [S1, S2].")
    response["citations"][1]["excerpt"] = "Fabricated regulation."

    with pytest.raises(ValueError):
        validate_citations(response, source_map)


def test_grouped_citation_missing_inline_source(source_map):
    with pytest.raises(ValueError):
        validate_citations(
            make_response("Check email [S1]."),
            source_map
        )


def test_non_answer_with_grouped_citations(source_map):
    response = {
        "status": "INSUFFICIENT_INFORMATION",
        "answer": "Insufficient information [S1, S2].",
        "citations": []
    }

    with pytest.raises(ValueError):
        validate_citations(response, source_map)
