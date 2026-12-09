"""Tests for the RAG prompt builder."""

import pytest

from app.documents import Chunk
from app.prompts import RAG_SYSTEM_PROMPT, build_rag_prompt


def test_prompt_numbers_chunks_and_includes_question() -> None:
    chunks = [
        Chunk(text="Refunds take 5 days.", source="policy.pdf", index=0),
        Chunk(text="Returns need a receipt.", source="policy.pdf", index=1),
    ]

    prompt = build_rag_prompt("How long do refunds take?", chunks)

    assert "[1] (policy.pdf) Refunds take 5 days." in prompt
    assert "[2] (policy.pdf) Returns need a receipt." in prompt
    assert prompt.endswith("Question: How long do refunds take?")


def test_system_prompt_tells_model_to_refuse_when_unknown() -> None:
    assert "I don't know" in RAG_SYSTEM_PROMPT


def test_prompt_without_chunks_says_no_context() -> None:
    prompt = build_rag_prompt("Anything?", [])

    assert "(no context found)" in prompt

def test_empty_question_is_rejected() -> None:
    chunks = [Chunk(text="Some text.", source="doc.txt", index=0)]

    with pytest.raises(ValueError, match="question"):
        build_rag_prompt("   ", chunks)    