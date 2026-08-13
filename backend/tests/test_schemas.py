from __future__ import annotations

import pytest
from pydantic import ValidationError

from fauna_rag_api.schemas import RetrievalRequest


def test_normalizes_question_without_changing_words() -> None:
    request = RetrievalRequest.model_validate(
        {"question": "  Quais\n são\t as ameaças à onça-pintada?  "}
    )

    assert request.question == "Quais são as ameaças à onça-pintada?"
    assert request.top_k is None
    assert request.filters.document_ids == ()


@pytest.mark.parametrize("question", ["", " ", "\n\t", "x" * 4001])
def test_rejects_invalid_question(question: str) -> None:
    with pytest.raises(ValidationError):
        RetrievalRequest(question=question)


@pytest.mark.parametrize("top_k", [0, -1, 101])
def test_rejects_invalid_top_k(top_k: int) -> None:
    with pytest.raises(ValidationError):
        RetrievalRequest(question="pergunta", top_k=top_k)


def test_rejects_duplicate_or_invalid_document_filters() -> None:
    with pytest.raises(ValidationError, match="duplicatas"):
        RetrievalRequest.model_validate(
            {
                "question": "pergunta",
                "filters": {"document_ids": ["documento-a", "documento-a"]},
            }
        )
    with pytest.raises(ValidationError):
        RetrievalRequest.model_validate(
            {"question": "pergunta", "filters": {"document_ids": ["Documento A"]}}
        )


def test_rejects_unknown_request_fields() -> None:
    with pytest.raises(ValidationError):
        RetrievalRequest.model_validate({"question": "pergunta", "unknown": True})
