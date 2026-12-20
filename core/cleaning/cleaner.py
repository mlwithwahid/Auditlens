"""Deterministic, allow-listed dataset cleaning."""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

CURRENCY_PATTERN = re.compile(
    r"^\s*(?:\$\s*)?([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*$"
)
DATE_TEXT_PATTERN = re.compile(
    r"^(?:\d{1,4}[-/]\d{1,2}[-/]\d{1,4}|\d{1,2}-[A-Za-z]{3,9}-\d{4}"
    r"|[A-Za-z]{3,9}\s+\d{1,2},\s+\d{4})$"
)
SMALL_CANONICAL_SET_LIMIT = 10
MIN_CURRENCY_PARSE_RATE = 0.95
MIN_DATE_INFERENCE_VALUES = 50
CLEANING_VERSION = "v3"


class CleaningLog(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation: Literal[
        "strip_whitespace",
        "normalize_case",
        "currency_to_float",
        "parse_date",
    ]
    column: str
    cells_changed: int = Field(ge=0)
    failed_to_parse_count: int = Field(ge=0)
    failed_to_parse_share: float = Field(ge=0.0, le=1.0)
    example_before: str | None = None
    example_after: str | None = None
    mapping: dict[str, str] = Field(default_factory=dict)
    mapping_counts: dict[str, int] = Field(default_factory=dict)
    flagged: bool = False
    note: str | None = None
    inference: dict[str, str | int] | None = None
    unambiguous_count: int | None = Field(default=None, ge=0)
    ambiguous_count: int | None = Field(default=None, ge=0)


@dataclass(frozen=True)
class CleaningResult:
    dataframe: pd.DataFrame
    logs: list[CleaningLog]
    parquet_path: Path


def _is_missing(value: object) -> bool:
    return bool(pd.isna(value))


def _masked(value: object) -> str:
    from core.ingest.pii import mask_value

    return mask_value(str(value))


def _is_text_series(series: pd.Series) -> bool:
    values = series.dropna()
    return not values.empty and all(isinstance(value, str) for value in values)


def _parse_currency(value: str) -> float | None:
    match = CURRENCY_PATTERN.fullmatch(value)
    if match is None:
        return None
    return float(match.group(1).replace(",", ""))


def _parse_date(
    value: str,
    convention: Literal["month-first", "day-first"] | None = None,
) -> tuple[pd.Timestamp | None, str | None]:
    named_formats = ("%d-%b-%Y", "%d-%B-%Y", "%b %d, %Y", "%B %d, %Y")
    for date_format in named_formats:
        try:
            return pd.Timestamp(datetime.strptime(value, date_format)), None
        except ValueError:
            continue

    year_first = re.fullmatch(r"(\d{4})([-/])(\d{1,2})\2(\d{1,2})", value)
    if year_first is not None:
        try:
            return pd.Timestamp(datetime.strptime(
                value,
                "%Y-%m-%d" if year_first.group(2) == "-" else "%Y/%m/%d",
            )), None
        except ValueError:
            return None, "invalid"

    numeric = re.fullmatch(r"(\d{1,2})([-/])(\d{1,2})\2(\d{4})", value)
    if numeric is None:
        return None, "invalid"
    first, second = int(numeric.group(1)), int(numeric.group(3))
    separator = numeric.group(2)
    if not 1 <= first <= 31 or not 1 <= second <= 31:
        return None, "invalid"
    if first > 12 and second <= 12:
        date_format = f"%d{separator}%m{separator}%Y"
        classification = "day-first"
    elif second > 12 and first <= 12:
        date_format = f"%m{separator}%d{separator}%Y"
        classification = "month-first"
    elif first <= 12 and second <= 12:
        if convention is None:
            return None, "ambiguous"
        date_format = (
            f"%m{separator}%d{separator}%Y"
            if convention == "month-first"
            else f"%d{separator}%m{separator}%Y"
        )
        classification = "ambiguous"
    else:
        return None, "invalid"

    try:
        return pd.Timestamp(datetime.strptime(value, date_format)), classification
    except ValueError:
        return None, "invalid"


def _record(
    operation: Literal[
        "strip_whitespace",
        "normalize_case",
        "currency_to_float",
        "parse_date",
    ],
    column: str,
    *,
    cells_changed: int = 0,
    failures: int = 0,
    non_missing_count: int = 0,
    before: object | None = None,
    after: object | None = None,
    mapping: dict[str, str] | None = None,
    mapping_counts: dict[str, int] | None = None,
    flagged: bool = False,
    note: str | None = None,
    inference: dict[str, str | int] | None = None,
    unambiguous_count: int | None = None,
    ambiguous_count: int | None = None,
) -> CleaningLog:
    return CleaningLog(
        operation=operation,
        column=column,
        cells_changed=cells_changed,
        failed_to_parse_count=failures,
        failed_to_parse_share=failures / non_missing_count if non_missing_count else 0.0,
        example_before=_masked(before) if before is not None else None,
        example_after=_masked(after) if after is not None else None,
        mapping=mapping or {},
        mapping_counts=mapping_counts or {},
        flagged=flagged,
        note=note,
        inference=inference,
        unambiguous_count=unambiguous_count,
        ambiguous_count=ambiguous_count,
    )


def _strip_text_and_headers(dataframe: pd.DataFrame) -> list[CleaningLog]:
    logs: list[CleaningLog] = []
    original_headers = list(dataframe.columns)
    stripped_headers = [
        header.strip() if isinstance(header, str) else header
        for header in original_headers
    ]
    if stripped_headers != original_headers:
        if len(set(stripped_headers)) != len(stripped_headers):
            logs.append(_record(
                "strip_whitespace",
                "__headers__",
                flagged=True,
                note="Header trimming would create duplicate column names; headers unchanged.",
                before=next(
                    header
                    for header, stripped in zip(
                        original_headers,
                        stripped_headers,
                        strict=True,
                    )
                    if header != stripped
                ),
                after=next(
                    stripped
                    for header, stripped in zip(
                        original_headers,
                        stripped_headers,
                        strict=True,
                    )
                    if header != stripped
                ),
            ))
        else:
            changed_headers = [
                (before, after)
                for before, after in zip(
                    original_headers,
                    stripped_headers,
                    strict=True,
                )
                if before != after
            ]
            dataframe.columns = stripped_headers
            logs.append(_record(
                "strip_whitespace",
                "__headers__",
                cells_changed=len(changed_headers),
                before=changed_headers[0][0],
                after=changed_headers[0][1],
            ))

    if not dataframe.columns.is_unique:
        raise ValueError("Cleaning requires unique column names.")

    for column in dataframe.columns:
        series = dataframe[column]
        original_values = series.tolist()
        if not any(
            isinstance(value, str) and not _is_missing(value)
            for value in original_values
        ):
            continue
        stripped_values = [
            value.strip() if isinstance(value, str) else value
            for value in original_values
        ]
        changed_positions = [
            position
            for position, (before, after) in enumerate(
                zip(original_values, stripped_values, strict=True)
            )
            if not _is_missing(before) and before != after
        ]
        count = len(changed_positions)
        if count:
            first_position = changed_positions[0]
            before = original_values[first_position]
            after = stripped_values[first_position]
            dataframe[column] = pd.Series(stripped_values, index=series.index)
            logs.append(_record(
                "strip_whitespace",
                str(column),
                cells_changed=count,
                before=before,
                after=after,
            ))
    return logs


def _normalize_case(dataframe: pd.DataFrame) -> list[CleaningLog]:
    logs: list[CleaningLog] = []
    for column in dataframe.columns:
        series = dataframe[column]
        if not _is_text_series(series):
            continue
        distinct_values = list(series.dropna().unique())
        if any(DATE_TEXT_PATTERN.fullmatch(value) for value in distinct_values):
            continue
        if any("$" in value or "," in value for value in distinct_values):
            continue
        if not all(any(char.isalpha() for char in value) for value in distinct_values):
            continue

        canonical_forms = {value.casefold() for value in distinct_values}
        if (
            len(canonical_forms) > SMALL_CANONICAL_SET_LIMIT
            or len(canonical_forms) == len(distinct_values)
        ):
            continue

        variant_counts = Counter(series.dropna().tolist())
        variants_by_form: dict[str, list[str]] = defaultdict(list)
        for value in distinct_values:
            variants_by_form[value.casefold()].append(value)
        canonical_by_form = {
            form: min(variants, key=lambda value: (-variant_counts[value], value))
            for form, variants in variants_by_form.items()
        }
        mapping = {
            value: canonical_by_form[value.casefold()]
            for value in distinct_values
        }
        original_values = series.tolist()
        normalized_values = [
            mapping.get(value, value) if isinstance(value, str) else value
            for value in original_values
        ]
        changed_positions = [
            position
            for position, (before, after) in enumerate(
                zip(original_values, normalized_values, strict=True)
            )
            if not _is_missing(before) and before != after
        ]
        count = len(changed_positions)
        if not count:
            continue
        first_position = changed_positions[0]
        before = original_values[first_position]
        after = normalized_values[first_position]
        dataframe[column] = pd.Series(normalized_values, index=series.index)
        logs.append(_record(
            "normalize_case",
            str(column),
            cells_changed=count,
            before=before,
            after=after,
            mapping=mapping,
            mapping_counts=dict(variant_counts),
        ))
    return logs


def _convert_currency(dataframe: pd.DataFrame) -> list[CleaningLog]:
    logs: list[CleaningLog] = []
    for column in dataframe.columns:
        series = dataframe[column]
        if not _is_text_series(series):
            continue
        values = series.dropna()
        if any(DATE_TEXT_PATTERN.fullmatch(value) for value in values):
            continue
        if not any("$" in value or "," in value for value in values):
            continue

        parsed_values = [_parse_currency(value) for value in values.tolist()]
        failure_positions = [
            position for position, value in enumerate(parsed_values) if value is None
        ]
        failures = len(failure_positions)
        parse_rate = (len(parsed_values) - failures) / len(parsed_values)
        if failures or parse_rate < MIN_CURRENCY_PARSE_RATE:
            first_position = failure_positions[0] if failures else 0
            before = values.iloc[first_position]
            logs.append(_record(
                "currency_to_float",
                str(column),
                failures=failures,
                non_missing_count=len(values),
                before=before,
                after=before,
                flagged=True,
                note=(
                    f"{parse_rate:.1%} parsed; column left unconverted because "
                    f"{failures} value(s) failed or the 95% threshold was not met."
                ),
            ))
            continue

        parsed_iter = iter(parsed_values)
        converted = pd.Series(
            [
                next(parsed_iter) if not _is_missing(value) else float("nan")
                for value in series.tolist()
            ],
            index=series.index,
            dtype="float64",
        )
        dataframe[column] = converted
        logs.append(_record(
            "currency_to_float",
            str(column),
            cells_changed=len(values),
            non_missing_count=len(values),
            before=values.iloc[0],
            after=parsed_values[0],
        ))
    return logs


def _convert_dates(dataframe: pd.DataFrame) -> list[CleaningLog]:
    logs: list[CleaningLog] = []
    for column in dataframe.columns:
        series = dataframe[column]
        if not _is_text_series(series):
            continue
        values = series.dropna()
        if not any(DATE_TEXT_PATTERN.fullmatch(value) for value in values):
            continue

        parsed_results = [_parse_date(value) for value in values.tolist()]
        ambiguous_positions = [
            position
            for position, (_, reason) in enumerate(parsed_results)
            if reason == "ambiguous"
        ]
        month_first_count = sum(reason == "month-first" for _, reason in parsed_results)
        day_first_count = sum(reason == "day-first" for _, reason in parsed_results)
        unambiguous_count = month_first_count + day_first_count
        inference = None
        if (
            ambiguous_positions
            and unambiguous_count >= MIN_DATE_INFERENCE_VALUES
            and bool(month_first_count) != bool(day_first_count)
        ):
            convention = "month-first" if month_first_count else "day-first"
            for position in ambiguous_positions:
                parsed_results[position] = _parse_date(
                    values.iloc[position],
                    convention=convention,
                )
            inference = {
                "type": "INFERENCE",
                "convention": convention,
                "unambiguous_count": unambiguous_count,
                "ambiguous_count_resolved": len(ambiguous_positions),
            }

        unresolved_positions = [
            position
            for position, (parsed, reason) in enumerate(parsed_results)
            if parsed is None and reason == "ambiguous"
        ]
        failure_positions = [
            position
            for position, (_, reason) in enumerate(parsed_results)
            if reason == "invalid"
        ]
        failures = len(failure_positions)
        if unresolved_positions or failure_positions:
            first_position = min(unresolved_positions + failure_positions)
            before = values.iloc[first_position]
            note_parts = [
                f"{len(unresolved_positions)} ambiguous value(s) remain unresolved",
                f"{failures} value(s) failed date parsing",
                f"{unambiguous_count} unambiguous value(s) supplied convention evidence",
            ]
            if inference is not None:
                note_parts.append(
                    f"{inference['convention']} inference resolved "
                    f"{inference['ambiguous_count_resolved']} ambiguous value(s)"
                )
            note = (
                "Date parsing unresolved: "
                + "; ".join(note_parts)
                + "; column left unchanged."
            )
            logs.append(_record(
                "parse_date",
                str(column),
                failures=failures,
                non_missing_count=len(values),
                before=before,
                after=before,
                flagged=True,
                note=note,
                inference=inference,
                unambiguous_count=unambiguous_count,
                ambiguous_count=len(ambiguous_positions),
            ))
            continue

        parsed_iter = iter(parsed_results)
        converted = pd.Series(
            [
                next(parsed_iter)[0] if not _is_missing(value) else pd.NaT
                for value in series.tolist()
            ],
            index=series.index,
            dtype="datetime64[ns]",
        )
        dataframe[column] = converted
        logs.append(_record(
            "parse_date",
            str(column),
            cells_changed=len(values),
            non_missing_count=len(values),
            before=values.iloc[0],
            after=parsed_results[0][0],
            inference=inference,
            unambiguous_count=unambiguous_count,
            ambiguous_count=len(ambiguous_positions),
        ))
    return logs


def clean_table(
    dataframe: pd.DataFrame,
    dataset_id: str,
    work_dir: str | Path,
) -> CleaningResult:
    """Clean an in-memory table and write its Parquet working copy."""
    from core.ingest.loader import save_working_copy

    cleaned = dataframe.copy(deep=True)
    logs = _strip_text_and_headers(cleaned)
    logs.extend(_normalize_case(cleaned))
    logs.extend(_convert_currency(cleaned))
    logs.extend(_convert_dates(cleaned))
    parquet_path = save_working_copy(cleaned, dataset_id, work_dir)
    return CleaningResult(dataframe=cleaned, logs=logs, parquet_path=parquet_path)


def cleaning_summary(logs: list[CleaningLog]) -> list[str]:
    """Return a concise, value-safe summary for inclusion in an analyst profile."""
    changed_by_operation: dict[str, list[CleaningLog]] = defaultdict(list)
    flagged_logs: list[CleaningLog] = []
    for entry in logs:
        if entry.flagged:
            flagged_logs.append(entry)
        elif entry.cells_changed:
            if entry.operation != "parse_date":
                changed_by_operation[entry.operation].append(entry)

    summary = []
    for entry in logs:
        if entry.operation != "parse_date" or entry.flagged or not entry.cells_changed:
            continue
        if entry.inference is None:
            inference_text = (
                "no convention inference applied; "
                f"{entry.unambiguous_count or 0} unambiguous value(s), "
                f"{entry.ambiguous_count or 0} ambiguous value(s) resolved"
            )
        else:
            inference_text = (
                f"INFERENCE applied: {entry.inference['convention']}; "
                f"{entry.inference['unambiguous_count']} unambiguous value(s), "
                f"{entry.inference['ambiguous_count_resolved']} ambiguous value(s) resolved"
            )
        summary.append(
            f"Date column {entry.column} is already datetime; {inference_text}; "
            f"{entry.cells_changed} non-missing value(s) parsed."
        )
    for operation, entries in sorted(changed_by_operation.items()):
        columns = list(dict.fromkeys(entry.column for entry in entries))
        column_list = ", ".join(columns[:5])
        if len(columns) > 5:
            column_list += f", and {len(columns) - 5} more"
        summary.append(
            f"{operation} on {column_list}: "
            f"{sum(entry.cells_changed for entry in entries)} cell(s) changed."
        )
    for entry in flagged_logs:
        if entry.operation == "parse_date":
            summary.append(
                f"DATE PARSING UNRESOLVED on {entry.column}: "
                f"{entry.unambiguous_count or 0} unambiguous value(s), "
                f"{entry.ambiguous_count or 0} ambiguous value(s), "
                f"{entry.failed_to_parse_count} failed value(s) "
                f"({entry.failed_to_parse_share:.1%}); unchanged. {entry.note or ''}"
            )
        else:
            summary.append(
                (
                    f"FLAGGED {entry.operation} on {entry.column}: "
                    f"{entry.failed_to_parse_count} failure(s) "
                    f"({entry.failed_to_parse_share:.1%}); unchanged. {entry.note or ''}"
                ).strip()
            )
    return summary or ["No cleaning changes or flags."]
