import re
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict

from core.cleaning import CleaningLog, cleaning_summary

from .pii import detect_pii_columns, mask_text

INJECTION_PHRASES = ("ignore previous instructions", "system prompt")
NUMBER_TEXT_PATTERN = re.compile(
    r"^\s*[($]?[-+]?\d{1,3}(?:,\d{3})*(?:\.\d+)?%?\)?\s*$"
)


class ColumnProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    inferred_type: str
    missing_count: int
    missing_rate: float
    distinct_count: int
    min_value: Any | None = None
    max_value: Any | None = None
    samples: list[str]
    suspicious_text: bool = False


class DatasetProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    row_count: int
    column_count: int
    columns: list[ColumnProfile]
    duplicate_row_count: int
    date_text_columns: list[str]
    number_text_columns: list[str]
    pii_columns: list[str]
    cleaning_summary: list[str]
    profile_notes: list[str]


def _json_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def _inferred_type(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series.dtype):
        return "boolean"
    if pd.api.types.is_integer_dtype(series.dtype):
        return "integer"
    if pd.api.types.is_float_dtype(series.dtype):
        return "float"
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        return "datetime"
    if pd.api.types.is_timedelta64_dtype(series.dtype):
        return "timedelta"
    if pd.api.types.is_string_dtype(series.dtype) or pd.api.types.is_object_dtype(series.dtype):
        return "text"
    return str(series.dtype)


def _looks_like_date(series: pd.Series) -> bool:
    if (
        not pd.api.types.is_object_dtype(series.dtype)
        and not pd.api.types.is_string_dtype(series.dtype)
    ):
        return False
    non_null = series.dropna().astype(str)
    if non_null.empty:
        return False
    parsed = pd.to_datetime(non_null, errors="coerce", format="mixed")
    return len(parsed) > 0 and parsed.notna().mean() >= 0.6


def _looks_like_number(series: pd.Series) -> bool:
    if (
        not pd.api.types.is_object_dtype(series.dtype)
        and not pd.api.types.is_string_dtype(series.dtype)
    ):
        return False
    non_null = series.dropna().astype(str)
    if non_null.empty:
        return False
    return non_null.map(lambda value: bool(NUMBER_TEXT_PATTERN.fullmatch(value))).mean() >= 0.6


def _is_suspicious(series: pd.Series) -> bool:
    combined = " ".join(series.dropna().astype(str).str.lower().tolist())
    return any(phrase in combined for phrase in INJECTION_PHRASES)


def profile(
    df: pd.DataFrame,
    *,
    cleaning_logs: list[CleaningLog] | None = None,
    cleaning_enabled: bool = True,
) -> DatasetProfile:
    """Build a JSON-serializable profile with masked samples and prompt-injection flags."""
    columns: list[ColumnProfile] = []
    date_text_columns: list[str] = []
    number_text_columns: list[str] = []
    samples_truncated = False
    logs = cleaning_logs or []
    date_flags = {
        entry.column for entry in logs if entry.operation == "parse_date" and entry.flagged
    }

    for name in df.columns:
        series = df[name]
        non_null = series.dropna()
        numeric = pd.api.types.is_numeric_dtype(series.dtype)
        date_like = pd.api.types.is_datetime64_any_dtype(series.dtype) or (
            str(name) not in date_flags and _looks_like_date(series)
        )

        if date_like:
            if _looks_like_date(series):
                date_text_columns.append(str(name))
                parsed = pd.to_datetime(non_null, errors="coerce", format="mixed")
                parsed = parsed.dropna()
                min_value = _json_value(parsed.min()) if not parsed.empty else None
                max_value = _json_value(parsed.max()) if not parsed.empty else None
            else:
                min_value = _json_value(non_null.min()) if not non_null.empty else None
                max_value = _json_value(non_null.max()) if not non_null.empty else None
        elif numeric:
            min_value = _json_value(non_null.min()) if not non_null.empty else None
            max_value = _json_value(non_null.max()) if not non_null.empty else None
        else:
            min_value = None
            max_value = None

        if _looks_like_number(series):
            number_text_columns.append(str(name))

        text_only = not numeric and str(name) not in number_text_columns
        samples = []
        for value in series.dropna().drop_duplicates().head(3):
            sample = str(value)
            if text_only and isinstance(value, str):
                sample = mask_text(sample)
            samples_truncated |= len(sample) > 80
            samples.append(sample[:80])
        missing_count = int(series.isna().sum())
        row_count = len(df)
        columns.append(ColumnProfile(
            name=str(name),
            inferred_type=_inferred_type(series),
            missing_count=missing_count,
            missing_rate=missing_count / row_count if row_count else 0.0,
            distinct_count=int(series.nunique(dropna=True)),
            min_value=min_value,
            max_value=max_value,
            samples=samples,
            suspicious_text=_is_suspicious(series),
        ))

    return DatasetProfile(
        row_count=len(df),
        column_count=len(df.columns),
        columns=columns,
        duplicate_row_count=int(df.duplicated().sum()),
        date_text_columns=date_text_columns,
        number_text_columns=number_text_columns,
        pii_columns=detect_pii_columns(df),
        cleaning_summary=(
            cleaning_summary(logs)
            if cleaning_enabled
            else ["Cleaning disabled; raw values retained."]
        ),
        profile_notes=(
            ["Sample values longer than 80 characters were truncated."]
            if samples_truncated
            else []
        ),
    )
