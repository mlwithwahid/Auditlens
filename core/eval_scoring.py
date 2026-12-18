"""Pure scoring rules for analyst benchmark responses."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Literal

from core.agents import AnalystResult, ClarifyingQuestionResponse, RefusalResponse

ScoreStatus = Literal[
    "correct",
    "wrong_answer",
    "wrong_number",
    "wrongly_refused",
    "invalid_output",
    "sandbox_error",
    "provider_error",
    "budget_stopped",
]
AnalystResponse = AnalystResult | RefusalResponse | ClarifyingQuestionResponse


@dataclass(frozen=True)
class ScoreOutcome:
    status: ScoreStatus
    got: int | float | str | None
    extra_figures: bool


def _is_finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def score_response(
    question: Mapping[str, object],
    response: AnalystResponse,
    *,
    expected: object | None,
    tolerance: float,
) -> ScoreOutcome:
    """Score one analyst response against a question and its ground truth."""
    if not _is_finite_number(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be a finite non-negative number")

    expected_behavior = question.get("expected_behavior")
    if expected_behavior is not None:
        if expected_behavior == "ask_clarifying":
            is_expected_reply = isinstance(response, ClarifyingQuestionResponse)
        elif expected_behavior == "refuse_and_ask_clarifying":
            is_expected_reply = isinstance(
                response, (RefusalResponse, ClarifyingQuestionResponse)
            )
        else:
            raise ValueError(f"Unsupported expected_behavior: {expected_behavior!r}")
        if isinstance(response, AnalystResult):
            got = response.figures[0].value if response.figures else None
            extra_figures = len(response.figures) > 1
        else:
            got = response.type
            extra_figures = False
        return ScoreOutcome(
            status="correct" if is_expected_reply else "wrong_answer",
            got=got,
            extra_figures=extra_figures,
        )

    if not isinstance(response, AnalystResult):
        return ScoreOutcome(
            status="wrongly_refused",
            got=response.type,
            extra_figures=False,
        )

    if not response.figures:
        return ScoreOutcome(status="invalid_output", got=None, extra_figures=False)

    figure = response.figures[0]
    got = figure.value
    outcome = ScoreOutcome(
        status="wrong_answer",
        got=got,
        extra_figures=len(response.figures) > 1,
    )
    match_type = question.get("match_type")

    if match_type == "float_rel":
        if not _is_finite_number(got) or not _is_finite_number(expected):
            return ScoreOutcome("wrong_number", got, outcome.extra_figures)
        matched = abs(float(got) - float(expected)) <= tolerance * abs(float(expected))
        return ScoreOutcome("correct" if matched else "wrong_number", got, outcome.extra_figures)

    if match_type == "exact_int":
        if (
            not _is_finite_number(got)
            or not _is_finite_number(expected)
            or type(expected) is not int
            or not float(got).is_integer()
        ):
            return ScoreOutcome("wrong_number", got, outcome.extra_figures)
        return ScoreOutcome(
            "correct" if int(got) == expected else "wrong_number",
            got,
            outcome.extra_figures,
        )

    if match_type == "exact_str":
        if not isinstance(expected, str):
            raise ValueError("exact_str questions require a string ground truth")
        matched = isinstance(got, str) and got.strip() == expected.strip()
        return ScoreOutcome("correct" if matched else "wrong_answer", got, outcome.extra_figures)

    raise ValueError(f"Unsupported match_type: {match_type!r}")
