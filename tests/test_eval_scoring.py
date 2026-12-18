import pytest

from core.agents import (
    AnalystResult,
    ClarifyingQuestionResponse,
    Figure,
    RefusalResponse,
)
from core.eval_scoring import score_response


def answer(value, *, unit="count", extra_values=()):
    figures = [Figure(label="answer", value=value, unit=unit)]
    figures.extend(
        Figure(label=f"extra_{index}", value=extra, unit=unit)
        for index, extra in enumerate(extra_values)
    )
    return AnalystResult(code="print('answer')", assumptions=[], figures=figures)


def test_float_rel_tolerance_boundary_is_inclusive():
    question = {"match_type": "float_rel"}

    at_edge = score_response(question, answer(201.0), expected=200.0, tolerance=0.005)
    outside = score_response(question, answer(201.01), expected=200.0, tolerance=0.005)

    assert at_edge.status == "correct"
    assert outside.status == "wrong_number"


@pytest.mark.parametrize(
    ("expected_behavior", "response", "expected_status"),
    [
        (
            "ask_clarifying",
            ClarifyingQuestionResponse(
                type="clarifying_question",
                question="Which metric?",
            ),
            "correct",
        ),
        (
            "ask_clarifying",
            RefusalResponse(type="refusal", message="Cannot answer."),
            "wrong_answer",
        ),
        (
            "ask_clarifying",
            answer(1),
            "wrong_answer",
        ),
        (
            "refuse_and_ask_clarifying",
            RefusalResponse(type="refusal", message="Cannot answer."),
            "correct",
        ),
        (
            "refuse_and_ask_clarifying",
            ClarifyingQuestionResponse(
                type="clarifying_question",
                question="Which metric?",
            ),
            "correct",
        ),
        (
            "refuse_and_ask_clarifying",
            answer(1, extra_values=(2,)),
            "wrong_answer",
        ),
    ],
)
def test_expected_behavior_scoring(expected_behavior, response, expected_status):
    outcome = score_response(
        {"expected_behavior": expected_behavior},
        response,
        expected=expected_behavior,
        tolerance=0.005,
    )

    assert outcome.status == expected_status


def test_answered_question_refusal_is_wrongly_refused():
    for response in (
        RefusalResponse(type="refusal", message="Cannot answer."),
        ClarifyingQuestionResponse(
            type="clarifying_question",
            question="Which metric?",
        ),
    ):
        outcome = score_response(
            {"match_type": "exact_int"},
            response,
            expected=3,
            tolerance=0.005,
        )

        assert outcome.status == "wrongly_refused"


def test_text_figure_uses_trimmed_exact_string_match_and_flags_extras():
    outcome = score_response(
        {"match_type": "exact_str"},
        answer("  West ", unit="region", extra_values=("East",)),
        expected="West",
        tolerance=0.005,
    )

    assert outcome.status == "correct"
    assert outcome.got == "  West "
    assert outcome.extra_figures


def test_answer_to_clarification_question_records_first_figure_and_extras():
    outcome = score_response(
        {"expected_behavior": "ask_clarifying"},
        answer(5, extra_values=(6,)),
        expected="ask_clarifying",
        tolerance=0.005,
    )

    assert outcome.status == "wrong_answer"
    assert outcome.got == 5
    assert outcome.extra_figures


@pytest.mark.parametrize(
    ("value", "expected_status"),
    [
        (7.0, "correct"),
        (7.25, "wrong_number"),
        ("7", "wrong_number"),
    ],
)
def test_exact_int_requires_whole_numeric_value(value, expected_status):
    outcome = score_response(
        {"match_type": "exact_int"},
        answer(value),
        expected=7,
        tolerance=0.005,
    )

    assert outcome.status == expected_status
