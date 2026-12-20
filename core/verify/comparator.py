"""Pure comparison of one analyst figure value and one verifier value."""

from decimal import Decimal, InvalidOperation
from math import isfinite
from typing import TypeAlias

from .models import ComparisonResult, Rules

SupportedValue: TypeAlias = int | float | str


def _supported_value(value: object) -> SupportedValue | None:
    if type(value) is int or type(value) is str:
        return value
    if type(value) is float and isfinite(value):
        return value
    return None


def _is_whole_number(value: int | float) -> bool:
    return type(value) is int or (type(value) is float and value.is_integer())


def _decimal(value: int | float) -> Decimal:
    return Decimal(str(value))


def _result(
    status: str,
    verifier_value: SupportedValue | None,
    reason: str,
) -> ComparisonResult:
    return ComparisonResult(
        status=status,
        verifier_value=verifier_value,
        reason=reason,
    )


def compare_values(
    analyst_value: object,
    verifier_value: object,
    unit: object,
    rules: Rules,
) -> ComparisonResult:
    """Compare values using only their types, the analyst figure unit, and validated rules."""
    # Whole-number pairs are exact unless the unit is percent; percent uses absolute tolerance.
    # Other numbers use relative tolerance against the verifier value (exact if it is zero);
    # text is trimmed and compared case-insensitively.
    analyst = _supported_value(analyst_value)
    verifier = _supported_value(verifier_value)

    if analyst is None or verifier is None:
        missing = analyst_value is None or verifier_value is None
        reason = (
            "Both values are required."
            if missing
            else "Values must be finite integers, decimals, or text."
        )
        return _result("UNVERIFIABLE", verifier, reason)
    if not isinstance(rules, Rules):
        return _result("UNVERIFIABLE", verifier, "Validated comparison rules are required.")
    if not isinstance(unit, str):
        return _result("UNVERIFIABLE", verifier, "The analyst figure unit must be text.")

    analyst_is_text = type(analyst) is str
    verifier_is_text = type(verifier) is str
    if analyst_is_text != verifier_is_text:
        return _result(
            "UNVERIFIABLE",
            verifier,
            "Analyst and verifier values have incompatible types.",
        )

    if analyst_is_text:
        matched = analyst.strip().casefold() == verifier.strip().casefold()
        return _result(
            "VERIFIED" if matched else "MISMATCH",
            verifier,
            "Text values match after trimming whitespace and ignoring case."
            if matched
            else "Text values differ after trimming whitespace and ignoring case.",
        )

    normalized_unit = unit.strip().casefold()
    is_percent = normalized_unit in {"%", "percent", "percentage"}
    try:
        analyst_decimal = _decimal(analyst)
        verifier_decimal = _decimal(verifier)
        difference = abs(analyst_decimal - verifier_decimal)

        if not is_percent and _is_whole_number(analyst) and _is_whole_number(verifier):
            matched = analyst_decimal == verifier_decimal
            reason = (
                "Whole-number values match exactly."
                if matched
                else "Whole-number values differ."
            )
        elif is_percent:
            tolerance = Decimal(str(rules.percent_absolute_tolerance))
            matched = difference <= tolerance
            reason = (
                "Absolute percentage difference is within tolerance."
                if matched
                else "Absolute percentage difference exceeds tolerance."
            )
        elif verifier_decimal == 0:
            matched = difference == 0
            reason = (
                "Verifier reference is zero; values match exactly."
                if matched
                else "Verifier reference is zero; values must match exactly."
            )
        else:
            tolerance = Decimal(str(rules.money_and_ratios_relative_tolerance))
            matched = difference <= tolerance * abs(verifier_decimal)
            reason = (
                "Relative difference is within tolerance."
                if matched
                else "Relative difference exceeds tolerance."
            )
    except (InvalidOperation, OverflowError, ValueError):
        return _result("UNVERIFIABLE", verifier, "Numeric values could not be compared safely.")

    return _result("VERIFIED" if matched else "MISMATCH", verifier, reason)
