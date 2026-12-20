"""Conservatively associate cleaning flags with quoted and unquoted SQL column identifiers."""

import re
from collections.abc import Sequence

from core.cleaning import CleaningLog

from .models import CleaningFlag, ComparisonResult

QUOTED_IDENTIFIER = re.compile(r'"((?:[^"]|"")*)"')
SQL_STRING = re.compile(r"'(?:''|[^'])*'")
SQL_COMMENT = re.compile(r"--[^\r\n]*|/\*.*?\*/", re.DOTALL)


def _unquoted_sql(sql: str) -> str:
    masked = SQL_STRING.sub(lambda match: " " * len(match.group()), sql)
    masked = QUOTED_IDENTIFIER.sub(lambda match: " " * len(match.group()), masked)
    return SQL_COMMENT.sub(lambda match: " " * len(match.group()), masked)


def cleaning_flags_for_columns_used(
    sql: str,
    cleaning_logs: Sequence[CleaningLog],
) -> list[CleaningFlag]:
    """Return flagged logs whose column appears as a quoted or unquoted SQL identifier.

    Matching is lexical and can conservatively match aliases or other identifier text; it does
    not resolve aliases, CTEs, or SQL name scope.
    """
    used_columns = {
        match.group(1).replace('""', '"').casefold()
        for match in QUOTED_IDENTIFIER.finditer(sql)
    }
    unquoted_sql = _unquoted_sql(sql)
    return [
        CleaningFlag(
            column=entry.column,
            operation=entry.operation,
            failed_to_parse_count=entry.failed_to_parse_count,
            failed_to_parse_share=entry.failed_to_parse_share,
        )
        for entry in cleaning_logs
        if entry.flagged
        and (
            entry.column.casefold() in used_columns
            or re.search(
                r"(?<![\w$])"
                + r"\s+".join(re.escape(part) for part in entry.column.split())
                + r"(?![\w$])",
                unquoted_sql,
                re.IGNORECASE,
            )
        )
    ]


def pre_execution_gate(
    sql: str,
    cleaning_logs: Sequence[CleaningLog],
) -> ComparisonResult | None:
    """Return an unverifiable result when SQL uses a column with a flagged cleaning log."""
    flags = cleaning_flags_for_columns_used(sql, cleaning_logs)
    if not flags:
        return None

    columns = ", ".join(flag.column for flag in flags)
    return ComparisonResult(
        status="UNVERIFIABLE",
        verifier_value=None,
        reason=f"Verifier SQL uses column(s) flagged by cleaning: {columns}.",
        verifier_sql=sql,
        cleaning_flags_for_columns_used=flags,
    )
