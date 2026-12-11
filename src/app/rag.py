"""Answer a question from a PDF: retrieve chunks, build the prompt, ask the LLM."""

from dataclasses import dataclass

from app.llm import ask_llm
from app.prompts import RAG_SYSTEM_PROMPT, build_rag_prompt
from app.search import SearchHit, VectorIndex


@dataclass(frozen=True)
class Citation:
    """Where a piece of the answer came from."""

    source: str
    page_number: int
    text: str


@dataclass(frozen=True)
class Answer:
    """The model's answer plus the chunks it was given."""

    text: str
    citations: list[Citation]


def answer_question(question: str, index: VectorIndex, top_k: int = 3) -> Answer:
    """Find the best chunks, ask the LLM with them, and return answer and sources."""
    hits: list[SearchHit] = index.search(question, top_k=top_k)
    chunks = [hit.chunk for hit in hits]

    prompt = build_rag_prompt(question, chunks)
    text = ask_llm(prompt, system=RAG_SYSTEM_PROMPT)

    citations = [
        Citation(source=chunk.source, page_number=chunk.page_number, text=chunk.text)
        for chunk in chunks
    ]
    return Answer(text=text.strip(), citations=citations)