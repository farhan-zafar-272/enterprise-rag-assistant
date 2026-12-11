"""Run the RAG pipeline on a question set, score the answers, and write a report."""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

from app.config import settings
from app.documents import chunk_pages
from app.pdf_reader import read_pdf_pages
from app.rag import answer_question
from app.search import VectorIndex

QUESTIONS_PATH = Path("evals/questions.json")
REPORT_PATH = Path("docs/evaluation.md")
PDF_PATH = Path("data/refund_policy.pdf")
REFUSAL_PHRASES = ("i don't know", "i do not know")


@dataclass(frozen=True)
class EvalCase:
    """One question in the evaluation set."""

    question: str
    answerable: bool
    expected_keywords: list[str]


@dataclass(frozen=True)
class EvalResult:
    """The outcome of one question."""

    case: EvalCase
    answer: str
    passed: bool
    reason: str


def score_answer(case: EvalCase, answer: str) -> tuple[bool, str]:
    """Return (passed, reason) for one answer."""
    text = answer.lower().replace("\u2019", "'")

    if not case.answerable:
        if any(phrase in text for phrase in REFUSAL_PHRASES):
            return True, "refused correctly"
        return False, "answered a question that is not in the document"

    missing = [kw for kw in case.expected_keywords if kw.lower() not in text]
    if missing:
        return False, "missing: " + ", ".join(missing)
    return True, "all expected keywords found"


def load_questions(path: Path = QUESTIONS_PATH) -> list[EvalCase]:
    """Read the question set from JSON."""
    items = json.loads(path.read_text(encoding="utf-8"))
    return [EvalCase(**item) for item in items]


def load_index() -> VectorIndex:
    """Build the same index the API uses (same PDF, same chunk size)."""
    pages = read_pdf_pages(PDF_PATH)
    chunks = chunk_pages(pages, source=PDF_PATH.name, size=300)
    return VectorIndex(chunks)


def write_report(results: list[EvalResult]) -> None:
    """Write a Markdown report that can be shown on GitHub."""
    passed = sum(r.passed for r in results)
    lines = [
        "# Evaluation report",
        "",
        f"Model: `{settings.llm_model}`",
        f"Result: **{passed}/{len(results)} passed**",
        "",
        "| Question | Expected | Answer | Result |",
        "|---|---|---|---|",
    ]
    for r in results:
        expected = (
            "I don't know" if not r.case.answerable
            else ", ".join(r.case.expected_keywords)
        )
        answer = " ".join(r.answer.split())[:150].replace("|", "/")
        status = "PASS" if r.passed else f"FAIL ({r.reason})"
        lines.append(f"| {r.case.question} | {expected} | {answer} | {status} |")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    cases = load_questions()
    index = load_index()

    results: list[EvalResult] = []
    for case in cases:
        answer = answer_question(case.question, index).text
        passed, reason = score_answer(case, answer)
        results.append(EvalResult(case, answer, passed, reason))
        print("PASS" if passed else "FAIL", "-", case.question, f"({reason})")

    write_report(results)
    passed_count = sum(r.passed for r in results)
    print(f"\n{passed_count}/{len(results)} passed. Report: {REPORT_PATH}")
    return 0 if passed_count == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())