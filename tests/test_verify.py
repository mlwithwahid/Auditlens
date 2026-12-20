import hashlib

import pytest
import yaml
from pydantic import ValidationError

from core.agents import Figure
from core.cleaning import CleaningLog
from core.verify import (
    VERIFIER_TABLE_NAME,
    Comparison,
    ComparisonResult,
    Rules,
    SQLValidationError,
    build_ledger_entries,
    cleaning_flags_for_columns_used,
    compare_values,
    load_rules,
    pre_execution_gate,
    validate_sql,
)


@pytest.fixture
def rules():
    return Rules(
        money_and_ratios_relative_tolerance=0.005,
        percent_absolute_tolerance=0.05,
        statuses={
            "VERIFIED": "agree",
            "MISMATCH": "differ",
            "UNVERIFIABLE": "cannot compare",
        },
    )


def test_rules_load_and_validate_yaml_fixture(tmp_path, rules):
    rules_file = tmp_path / "rules.yaml"
    rules_file.write_text(
        yaml.safe_dump(rules.model_dump(mode="json")),
        encoding="utf-8",
    )

    assert load_rules(rules_file) == rules


def test_rules_reject_removed_single_figure_key():
    payload = {
        "money_and_ratios_relative_tolerance": 0.005,
        "percent_absolute_tolerance": 0.05,
        "single_figure_questions_only": True,
        "statuses": {
            "VERIFIED": "agree",
            "MISMATCH": "differ",
            "UNVERIFIABLE": "cannot compare",
        },
    }

    with pytest.raises(ValidationError, match="Remove the single_figure_questions_only line"):
        Rules.model_validate(payload)


@pytest.mark.parametrize("obsolete_key", ["counts", "text_compare"])
def test_rules_reject_obsolete_fields_with_clear_instructions(obsolete_key, tmp_path):
    payload = {
        "money_and_ratios_relative_tolerance": 0.005,
        "percent_absolute_tolerance": 0.05,
        "statuses": {
            "VERIFIED": "agree",
            "MISMATCH": "differ",
            "UNVERIFIABLE": "cannot compare",
        },
        obsolete_key: "obsolete",
    }
    rules_file = tmp_path / "rules.yaml"
    rules_file.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=f"Delete these obsolete lines.*{obsolete_key}"):
        load_rules(rules_file)


def test_current_rules_yaml_loads():
    rules = load_rules()

    assert rules.money_and_ratios_relative_tolerance == 0.005
    assert rules.percent_absolute_tolerance == 0.05
    assert set(rules.statuses) == {"VERIFIED", "MISMATCH", "UNVERIFIABLE"}


def test_rules_loader_fails_clearly_when_file_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="Verifier rules file is missing"):
        load_rules(tmp_path / "missing.yaml")


def test_whole_numbers_compare_exactly_for_non_percent_units(rules):
    assert compare_values(1871, 1880, "rows", rules).status == "MISMATCH"
    assert compare_values(2017, 2018, "year", rules).status == "MISMATCH"
    assert compare_values(1871.0, 1871, "other", rules).status == "VERIFIED"


def test_non_whole_number_uses_relative_tolerance_for_non_percent_units(rules):
    result = compare_values(145455, 145454.95, "rows", rules)

    assert result.status == "VERIFIED"
    assert "Relative difference is within tolerance" in result.reason


def test_zero_verifier_reference_requires_exact_match(rules):
    assert compare_values(0.0, 0.0, "ratio", rules).status == "VERIFIED"
    result = compare_values(0.1, 0.0, "ratio", rules)

    assert result.status == "MISMATCH"
    assert "reference is zero" in result.reason


def test_percent_uses_absolute_tolerance_even_for_whole_numbers(rules):
    assert compare_values(10, 10.04, "%", rules).status == "VERIFIED"
    assert compare_values(10, 10.06, "percentage", rules).status == "MISMATCH"


def test_text_compare_trims_whitespace_and_ignores_case(rules):
    assert compare_values("  West ", "west", "region", rules).status == "VERIFIED"
    assert compare_values("West", "East", "region", rules).status == "MISMATCH"


@pytest.mark.parametrize(
    ("analyst_value", "verifier_value"),
    [
        ("12", 12),
        (None, 12),
        (12, None),
        (float("nan"), 12),
        (12, float("inf")),
        (True, 1),
        ({"value": 1}, 1),
    ],
)
def test_incompatible_missing_and_odd_values_are_unverifiable(
    rules, analyst_value, verifier_value
):
    result = compare_values(analyst_value, verifier_value, "count", rules)

    assert result.status == "UNVERIFIABLE"
    assert result.reason


def test_non_text_unit_is_unverifiable(rules):
    result = compare_values(1, 1, None, rules)

    assert result.status == "UNVERIFIABLE"
    assert "unit must be text" in result.reason


def test_validator_accepts_select_cte_and_semicolon_inside_string():
    assert validate_sql("SELECT ';' AS marker FROM data;") == (
        "SELECT ';' AS marker FROM data;"
    )
    assert validate_sql(
        "WITH totals AS (SELECT SUM(amount) AS total FROM data) "
        "SELECT total FROM totals"
    )
    assert VERIFIER_TABLE_NAME == "data"


def test_validator_rejects_non_data_table_and_accepts_cte_and_quoted_data():
    with pytest.raises(SQLValidationError, match="Only table 'data'"):
        validate_sql("SELECT * FROM other_table")

    assert validate_sql("WITH x AS (SELECT * FROM data) SELECT * FROM x")
    assert validate_sql('SELECT * FROM "data"')


def test_validator_rejects_join_to_non_data_table_inside_cte():
    with pytest.raises(SQLValidationError, match="Only table 'data'"):
        validate_sql(
            "WITH x AS (SELECT * FROM data JOIN other_table ON data.id = other_table.id) "
            "SELECT * FROM x"
        )


def test_validator_rejects_comma_join_to_non_data_table():
    with pytest.raises(SQLValidationError, match="Only table 'data'"):
        validate_sql("SELECT * FROM data, other_table")


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1; SELECT 2",
        "SELECT ';'; DROP TABLE data",
        "SELECT 1 /*; SELECT 2*/",
        "SELECT 1 -- hidden statement\n; SELECT 2",
        "SELECT 1; -- hidden second statement",
    ],
)
def test_validator_rejects_multiple_statements_and_comments(sql):
    with pytest.raises(SQLValidationError):
        validate_sql(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "ATTACH 'file.db'",
        "SELECT * FROM data; ATTACH 'file.db'",
        "COPY data TO 'out.csv'",
        "PRAGMA version",
        "INSTALL httpfs",
        "LOAD httpfs",
        "CREATE TABLE x AS SELECT 1",
        "INSERT INTO data VALUES (1)",
        "UPDATE data SET x = 1",
        "DELETE FROM data",
        "DROP TABLE data",
        "ALTER TABLE data ADD COLUMN x INT",
        "TRUNCATE data",
        "VACUUM",
        "CALL some_procedure()",
    ],
)
def test_validator_rejects_mutating_or_control_statements(sql):
    with pytest.raises(SQLValidationError):
        validate_sql(sql)


@pytest.mark.parametrize(
    "function_name",
    [
        "read_csv",
        "read_parquet",
        "read_json",
        "read_blob",
        "glob",
        "httpfs",
        "http_get",
        "urlread",
        "parquet_scan",
        "csv_scan",
        "sqlite_scan",
        "write_file",
    ],
)
def test_validator_rejects_external_data_functions(function_name):
    with pytest.raises(SQLValidationError, match="Forbidden external-data function"):
        validate_sql(f"SELECT {function_name}('source') FROM data")


def test_validator_rejects_non_select_and_unbalanced_sql():
    for sql in ("VALUES (1)", "(SELECT 1)", "$ SELECT 1", "SELECT 1 + (2"):
        with pytest.raises(SQLValidationError):
            validate_sql(sql)


def test_cleaning_flags_match_quoted_identifiers_case_insensitively():
    flagged = CleaningLog(
        operation="parse_date",
        column="Order Date",
        cells_changed=0,
        failed_to_parse_count=2,
        failed_to_parse_share=0.1,
        flagged=True,
    )
    unflagged = CleaningLog(
        operation="currency_to_float",
        column="Sales",
        cells_changed=3,
        failed_to_parse_count=0,
        failed_to_parse_share=0.0,
        flagged=False,
    )

    result = cleaning_flags_for_columns_used(
        'SELECT "order date" FROM data',
        [flagged, unflagged],
    )

    assert len(result) == 1
    assert result[0].column == "Order Date"
    assert result[0].operation == "parse_date"


@pytest.mark.parametrize(
    "sql",
    [
        'SELECT "order date" FROM data',
        "SELECT ORDER DATE FROM data",
    ],
)
def test_pre_execution_gate_blocks_flagged_order_date_case_insensitively(sql):
    flagged = CleaningLog(
        operation="parse_date",
        column="Order Date",
        cells_changed=0,
        failed_to_parse_count=2,
        failed_to_parse_share=0.1,
        flagged=True,
    )

    result = pre_execution_gate(sql, [flagged])

    assert result is not None
    assert result.status == "UNVERIFIABLE"
    assert "Order Date" in result.reason
    assert result.verifier_sql == sql
    assert result.cleaning_flags_for_columns_used[0].column == "Order Date"


def test_pre_execution_gate_ignores_flagged_name_inside_string_literal():
    flagged = CleaningLog(
        operation="parse_date",
        column="Order Date",
        cells_changed=0,
        failed_to_parse_count=2,
        failed_to_parse_share=0.1,
        flagged=True,
    )

    assert pre_execution_gate("SELECT 'Order Date' FROM data", [flagged]) is None


def test_ledger_builds_one_entry_per_figure_with_stable_hashes():
    figures = [
        Figure(label="employee count", value=1871, unit="rows"),
        Figure(label="attrition rate", value=14.5, unit="percent"),
    ]
    comparison = Comparison(results=[
        ComparisonResult(
            status="MISMATCH",
            verifier_value=1880,
            reason="Whole-number values differ.",
            verifier_sql="SELECT COUNT(*) FROM data",
        ),
        ComparisonResult(
            status="VERIFIED",
            verifier_value=14.5,
            reason="Absolute percentage difference is within tolerance.",
        ),
    ])

    first = build_ledger_entries("h001", figures, comparison, "print('x')")
    second = build_ledger_entries("h001", figures, comparison, "print('x')")

    assert len(first) == 2
    assert first[0].analyst_value == 1871
    assert first[0].verifier_value == 1880
    assert first[0].status == "MISMATCH"
    assert first[0].analyst_code_hash == hashlib.sha256(b"print('x')").hexdigest()
    assert [entry.analyst_code_hash for entry in first] == [
        entry.analyst_code_hash for entry in second
    ]
    assert [entry.claim_id for entry in first] == [entry.claim_id for entry in second]


def test_ledger_rejects_unaligned_figure_and_comparison_lists():
    with pytest.raises(ValueError, match="number of comparison results"):
        build_ledger_entries(
            "q001",
            [Figure(label="sales", value=1, unit="count")],
            Comparison(results=[]),
            "code",
        )
