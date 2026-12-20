"""Conservatively associate cleaning flags with quoted SQL column identifiers."""

import re
from collections.abc import Sequence

from core.cleaning import CleaningLog

from .models import CleaningFlag

QUOTED_IDENTIFIER = re.compile(r'"((?:[^"]|"")*)"')


def cleaning_flags_for_columns_used(
    sql: str,
    cleaning_logs: Sequence[CleaningLog],
) -> list[CleaningFlag]:
    """Return flagged cleaning logs whose column appears as a quoted SQL identifier.

    This intentionally simple matcher misses unquoted references and may not resolve aliases,
    CTEs, or other SQL name-resolution cases.
    """
    used_columns = {
        match.group(1).replace('""', '"').casefold()
        for match in QUOTED_IDENTIFIER.finditer(sql)
    }
    return [
        CleaningFlag(
            column=entry.column,
            operation=entry.operation,
            failed_to_parse_count=entry.failed_to_parse_count,
            failed_to_parse_share=entry.failed_to_parse_share,
        )
        for entry in cleaning_logs
        if entry.flagged and entry.column.casefold() in used_columns
    ]
