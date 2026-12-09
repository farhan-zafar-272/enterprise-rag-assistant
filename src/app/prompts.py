"""Prompt templates for answering questions from retrieved context."""

from app.documents import Chunk

RAG_SYSTEM_PROMPT = (
    "Answer only using the numbered context. "
    "Cite the sources you used like [1] or [2]. "
    "If the answer is not in the context, reply exactly: I don't know."
)


def build_rag_prompt(question: str, chunks: list[Chunk]) -> str:
    """Build the user prompt: numbered context first, then the question."""
    if not question.strip():
        raise ValueError("question must not be empty")

    context = "\n\n".join(
        f"[{number}] ({chunk.source}) {chunk.text}"
        for number, chunk in enumerate(chunks, start=1)
    ) or "(no context found)"
    return f"Context:\n{context}\n\nQuestion: {question}"