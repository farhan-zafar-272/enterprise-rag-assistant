"""Tests for answer_question (fake index and fake LLM, no network)."""

import pytest

from app import rag
from app.documents import Chunk
from app.search import VectorIndex


class FakeIndex:
    """Returns one fixed chunk, like a real search would."""

    def search(self, question: str, top_k: int = 3):
        from app.search import SearchHit

        chunk = Chunk(text="Refunds take 5 days.", source="policy.pdf", index=0, page_number=1)
        return [SearchHit(chunk=chunk, score=0.9)]


def test_answer_contains_citation_from_retrieved_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rag, "ask_llm", lambda prompt, system: "5 days. [1]")

    result = rag.answer_question("How long do refunds take?", FakeIndex())

    assert result.text == "5 days. [1]"
    assert result.citations[0].source == "policy.pdf"
    assert result.citations[0].page_number == 1