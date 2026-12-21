import re

import pandas as pd

EMAIL_PATTERN = re.compile(
    r"(?<![\w.-])[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+"
    r"@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+(?![\w.-])"
)
INDIAN_PHONE_PATTERN = re.compile(
    r"(?<![\d.])(?:\+91[-\s]?|91[-\s]?|0)?[6-9]\d{9}(?![\d.])"
)
PAN_PATTERN = re.compile(r"(?<![A-Z0-9])[A-Z]{5}[0-9]{4}[A-Z](?![A-Z0-9])")
AADHAAR_PATTERN = re.compile(r"(?<![\d.])[2-9]\d{11}(?![\d.])")
NON_TEXT_FIELDS = {
    "analyst_code",
    "analyst_value",
    "columns",
    "expected",
    "generated_code",
    "got",
    "name",
    "rows",
    "value",
    "verifier_sql",
    "verifier_value",
}


def mask_value(value: str) -> str:
    """Mask PII and cap a value at 80 characters for safe profiling."""
    return mask_text(value)[:80]


def mask_text(value: str) -> str:
    """Mask recognized PII without truncating persisted text."""
    masked = EMAIL_PATTERN.sub(lambda match: _mask_email(match.group(0)), value)
    masked = INDIAN_PHONE_PATTERN.sub("***-***-****", masked)
    masked = PAN_PATTERN.sub(
        lambda match: match.group(0)[:2] + "*" * 6 + match.group(0)[-2:],
        masked,
    )
    masked = AADHAAR_PATTERN.sub(lambda match: "*" * 8 + match.group(0)[-4:], masked)
    return masked


def mask_structured_text(value: object, field_name: str | None = None) -> object:
    """Mask free-text strings in structured data while preserving result values."""
    if field_name in NON_TEXT_FIELDS:
        return value
    if isinstance(value, str):
        return mask_text(value)
    if isinstance(value, list):
        return [mask_structured_text(item) for item in value]
    if isinstance(value, dict):
        return {
            key: mask_structured_text(item, str(key))
            for key, item in value.items()
        }
    return value


def _mask_email(email: str) -> str:
    local, domain = email.rsplit("@", 1)
    visible = local[:2] if len(local) >= 2 else local[:1]
    return f"{visible}{'*' * max(1, len(local) - len(visible))}@{domain}"


def detect_pii_columns(df: pd.DataFrame) -> list[str]:
    """Return columns containing at least one recognized PII pattern."""
    pii_columns: list[str] = []
    patterns = (EMAIL_PATTERN, INDIAN_PHONE_PATTERN, PAN_PATTERN, AADHAAR_PATTERN)
    for column in df.columns:
        for value in df[column].dropna().head(1000):
            if not isinstance(value, str):
                continue
            if any(pattern.search(value) for pattern in patterns):
                pii_columns.append(str(column))
                break
    return pii_columns
