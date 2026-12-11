"""Tests for evaluation scoring and the question set (no LLM calls)."""

from app.evaluate import EvalCase, load_questions, score_answer


def test_answerable_question_passes_with_keyword() -> None:
    case = EvalCase("How many days?", answerable=True, expected_keywords=["14"])

    assert score_answer(case, "You have 14 days. [1]") == (True, "all expected keywords found")


def test_answerable_question_fails_when_keyword_missing() -> None:
    case = EvalCase("How many days?", answerable=True, expected_keywords=["14"])

    passed, reason = score_answer(case, "I don't know.")

    assert passed is False
    assert "14" in reason


def test_unanswerable_question_passes_with_refusal() -> None:
    case = EvalCase("Free shipping?", answerable=False, expected_keywords=[])

    assert score_answer(case, "I don\u2019t know.")[0] is True


def test_unanswerable_question_fails_when_model_invents_answer() -> None:
    case = EvalCase("Free shipping?", answerable=False, expected_keywords=[])

    assert score_answer(case, "Yes, shipping is free.")[0] is False


def test_question_set_is_valid() -> None:
    cases = load_questions()

    assert len(cases) >= 5
    assert any(not case.answerable for case in cases)
    assert all(case.question.strip() for case in cases)