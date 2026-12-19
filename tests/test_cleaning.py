import hashlib

import pandas as pd

from core.cleaning import clean_table
from core.ingest import load_table, profile


def test_strips_headers_and_text_and_writes_parquet_without_changing_source(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text(" name , notes \n Ada , ready \n", encoding="utf-8")
    source_hash = hashlib.sha256(source.read_bytes()).digest()

    result = clean_table(load_table(source), "synthetic", tmp_path / "work")

    assert result.dataframe.to_dict("records") == [{"name": "Ada", "notes": "ready"}]
    assert result.parquet_path.is_file()
    assert pd.read_parquet(result.parquet_path).equals(result.dataframe)
    assert hashlib.sha256(source.read_bytes()).digest() == source_hash
    assert [(entry.column, entry.cells_changed) for entry in result.logs] == [
        ("__headers__", 2),
        ("name", 1),
        ("notes", 1),
    ]


def test_case_normalization_requires_small_canonical_forms_and_logs_mapping(tmp_path):
    dataframe = pd.DataFrame({
        "region": ["NORTH", "north", "South", "SOUTH"],
        "unique": ["Alpha", "Bravo", "Charlie", "Delta"],
    })

    result = clean_table(dataframe, "synthetic", tmp_path)

    assert result.dataframe["region"].tolist() == ["north", "north", "south", "south"]
    assert result.dataframe["unique"].tolist() == ["Alpha", "Bravo", "Charlie", "Delta"]
    case_log = next(entry for entry in result.logs if entry.operation == "normalize_case")
    assert case_log.mapping == {
        "NORTH": "north",
        "north": "north",
        "South": "south",
        "SOUTH": "south",
    }


def test_currency_conversion_and_95_percent_failed_parse_report(tmp_path):
    valid_values = [f"${index:,}.50" for index in range(1, 20)]
    converted = clean_table(pd.DataFrame({"amount": valid_values}), "valid", tmp_path)

    assert pd.api.types.is_float_dtype(converted.dataframe["amount"])
    assert converted.dataframe.loc[0, "amount"] == 1.5
    assert next(
        entry for entry in converted.logs if entry.operation == "currency_to_float"
    ).failed_to_parse_count == 0

    dataframe = pd.DataFrame({"amount": valid_values + ["not a currency"]})
    result = clean_table(dataframe, "failed", tmp_path)
    report = next(entry for entry in result.logs if entry.operation == "currency_to_float")

    assert result.dataframe["amount"].equals(dataframe["amount"])
    assert report.flagged is True
    assert report.failed_to_parse_count == 1
    assert report.failed_to_parse_share == 0.05
    assert "95.0% parsed" in (report.note or "")
    assert report.example_before == report.example_after == "not a currency"


def test_currency_below_95_percent_is_left_unconverted_and_flagged(tmp_path):
    values = [f"${index}.00" for index in range(18)] + ["bad", "also bad"]

    result = clean_table(pd.DataFrame({"amount": values}), "below-threshold", tmp_path)
    report = next(entry for entry in result.logs if entry.operation == "currency_to_float")

    assert result.dataframe["amount"].tolist() == values
    assert report.failed_to_parse_count == 2
    assert report.failed_to_parse_share == 0.1
    assert report.flagged is True


def test_parses_unambiguous_dates_and_flags_ambiguous_dates(tmp_path):
    dataframe = pd.DataFrame({
        "day_first": ["13/01/2024", "14/02/2024"],
        "ambiguous": ["01/02/2024", "03/04/2024"],
    })

    result = clean_table(dataframe, "dates", tmp_path)

    assert pd.api.types.is_datetime64_any_dtype(result.dataframe["day_first"])
    assert result.dataframe["day_first"].dt.strftime("%Y-%m-%d").tolist() == [
        "2024-01-13",
        "2024-02-14",
    ]
    assert result.dataframe["ambiguous"].tolist() == ["01/02/2024", "03/04/2024"]
    date_log = next(
        entry for entry in result.logs
        if entry.operation == "parse_date" and entry.column == "ambiguous"
    )
    assert date_log.flagged is True
    assert date_log.failed_to_parse_count == 0
    assert "Both day-first and month-first" in (date_log.note or "")
    assert "ambiguous" not in profile(
        result.dataframe,
        cleaning_logs=result.logs,
    ).date_text_columns
