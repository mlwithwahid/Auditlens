"""Run verifier SQL through the existing isolated Docker sandbox."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from core.cleaning import CleaningLog
from core.sandbox.runner import run_code

from .cleaning_flags import pre_execution_gate
from .models import ComparisonResult
from .sql import SQLValidationError, validate_sql

MAX_RESULT_ROWS = 20
MAX_RESULT_COLUMNS = 10
SQL_INPUT_FILE = "query.sql"

FIXED_SQL_RUNNER = r'''
from datetime import date, datetime
from decimal import Decimal
import json
import math

import duckdb


def json_value(value):
    if isinstance(value, Decimal):
        if value == value.to_integral_value():
            return int(value)
        return float(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return {"unsupported_type": "non-finite numeric"}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    return {"unsupported_type": type(value).__name__}


with open("/data/query.sql", encoding="utf-8") as sql_file:
    sql = sql_file.read()

connection = duckdb.connect(":memory:")
connection.execute(
    "CREATE VIEW data AS SELECT * FROM read_parquet('/data/table.parquet')"
)
cursor = connection.execute(sql)
columns = [description[0] for description in cursor.description or []]
if len(columns) > 10:
    print(json.dumps({"error": "Query result exceeds 10 columns."}))
else:
    rows = cursor.fetchmany(21)
    if len(rows) > 20:
        print(json.dumps({"error": "Query result exceeds 20 rows."}))
    else:
        payload = {
            "columns": columns,
            "rows": [[json_value(value) for value in row] for row in rows],
        }
        print(json.dumps(payload, allow_nan=False, separators=(",", ":")))
'''


class _SQLRows(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    columns: list[str]
    rows: list[list[Any]]


@dataclass(frozen=True)
class SQLRunOutcome:
    columns: list[str] | None = None
    rows: list[list[Any]] | None = None
    rejection: ComparisonResult | None = None
    execution_error: str | None = None
    failure_reason: str | None = None


def _parse_output(stdout: str) -> tuple[_SQLRows | None, str | None]:
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError:
        return None, "Verifier SQL runner output was not valid JSON."

    if isinstance(payload, dict) and isinstance(payload.get("error"), str):
        return None, payload["error"]
    try:
        result = _SQLRows.model_validate(payload)
    except ValidationError:
        return None, "Verifier SQL runner output did not match the required result schema."

    if len(result.columns) > MAX_RESULT_COLUMNS:
        return None, "Query result exceeds 10 columns."
    if len(result.rows) > MAX_RESULT_ROWS:
        return None, "Query result exceeds 20 rows."
    if any(len(row) != len(result.columns) for row in result.rows):
        return None, "Verifier SQL runner returned rows with inconsistent column counts."
    return result, None


def run_sql(
    sql: str,
    parquet_path: str | Path,
    cleaning_logs: list[CleaningLog],
) -> SQLRunOutcome:
    """Validate, gate, and run a single verifier query against a cleaned Parquet copy."""
    try:
        validated_sql = validate_sql(sql)
    except SQLValidationError as error:
        return SQLRunOutcome(rejection=ComparisonResult(
            status="UNVERIFIABLE",
            verifier_value=None,
            reason=f"Verifier SQL was rejected: {error}",
            verifier_sql=sql,
        ))

    date_gate = pre_execution_gate(validated_sql, cleaning_logs)
    if date_gate is not None:
        return SQLRunOutcome(rejection=date_gate)

    resolved_parquet = Path(parquet_path).resolve(strict=True)
    if not resolved_parquet.is_file():
        raise ValueError(f"Cleaned Parquet path is not a file: {resolved_parquet}")
    query_path = resolved_parquet.parent / SQL_INPUT_FILE
    query_path.write_text(validated_sql, encoding="utf-8")

    sandbox_result = run_code(FIXED_SQL_RUNNER, resolved_parquet.parent)
    if sandbox_result.timed_out:
        return SQLRunOutcome(execution_error="Verifier SQL execution timed out.")
    if sandbox_result.truncated:
        return SQLRunOutcome(
            failure_reason="Verifier SQL runner output was truncated by the sandbox."
        )
    if not sandbox_result.ok:
        detail = sandbox_result.stderr.strip()
        reason = (
            f"Verifier SQL execution failed with exit code {sandbox_result.exit_code}."
        )
        if detail:
            reason = f"{reason} {detail}"
        return SQLRunOutcome(execution_error=reason)

    result, failure_reason = _parse_output(sandbox_result.stdout)
    if failure_reason:
        return SQLRunOutcome(failure_reason=failure_reason)
    if result is None:
        return SQLRunOutcome(failure_reason="Verifier SQL runner returned no result.")
    return SQLRunOutcome(columns=result.columns, rows=result.rows)
