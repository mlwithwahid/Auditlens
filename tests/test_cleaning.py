import hashlib

import pandas as pd
import pytest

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
    assert "Date parsing unresolved" in (date_log.note or "")
    assert "ambiguous" not in profile(
        result.dataframe,
        cleaning_logs=result.logs,
    ).date_text_columns


def _day_first_values(count):
    return [
        f"{13 + index % 16:02d}/{1 + index // 16:02d}/2024"
        for index in range(count)
    ]


def test_named_month_and_slash_dates_infer_convention_and_preserve_source(tmp_path):
    values = [
        *_day_first_values(50),
        "03/04/2024",
        "17-Jan-2024",
        "Jan 18, 2024",
        "2024-01-19",
        "",
    ]
    source = tmp_path / "dates.csv"
    pd.DataFrame({"date": values}).to_csv(source, index=False)
    source_hash = hashlib.sha256(source.read_bytes()).digest()
    original = load_table(source)
    original_copy = original.copy(deep=True)

    result = clean_table(original, "date-mix", tmp_path / "work")
    date_log = next(entry for entry in result.logs if entry.operation == "parse_date")
    summary = profile(result.dataframe, cleaning_logs=result.logs).cleaning_summary

    assert len(result.dataframe) == len(original)
    assert original.equals(original_copy)
    assert hashlib.sha256(source.read_bytes()).digest() == source_hash
    assert pd.api.types.is_datetime64_any_dtype(result.dataframe["date"])
    assert pd.api.types.is_datetime64_any_dtype(pd.read_parquet(result.parquet_path)["date"])
    assert result.dataframe.loc[50, "date"] == pd.Timestamp("2024-04-03")
    assert result.dataframe.loc[51, "date"] == pd.Timestamp("2024-01-17")
    assert pd.isna(result.dataframe.loc[54, "date"])
    assert not any(entry.operation == "currency_to_float" for entry in result.logs)
    assert date_log.inference == {
        "type": "INFERENCE",
        "convention": "day-first",
        "unambiguous_count": 50,
        "ambiguous_count_resolved": 1,
    }
    assert any(
        "Date column date is already datetime" in line
        and "INFERENCE applied: day-first" in line
        and "50 unambiguous" in line
        and "1 ambiguous" in line
        for line in summary
    )


def test_consistent_month_first_evidence_resolves_ambiguous_values(tmp_path):
    values = [
        f"{1 + index % 12:02d}/{13 + index % 16:02d}/2024"
        for index in range(50)
    ]
    values.append("03/04/2024")

    result = clean_table(pd.DataFrame({"date": values}), "month-first", tmp_path)
    report = next(entry for entry in result.logs if entry.operation == "parse_date")

    assert pd.api.types.is_datetime64_any_dtype(result.dataframe["date"])
    assert result.dataframe.loc[50, "date"] == pd.Timestamp("2024-03-04")
    assert report.inference == {
        "type": "INFERENCE",
        "convention": "month-first",
        "unambiguous_count": 50,
        "ambiguous_count_resolved": 1,
    }


@pytest.mark.parametrize(
    ("values", "unambiguous_count", "ambiguous_count"),
    [
        (["13/01/2024", "01/13/2024", "03/04/2024"], 2, 1),
        (["13/01/2024", "03/04/2024"], 1, 1),
    ],
)
def test_conflicting_or_insufficient_date_evidence_stays_unconverted(
    tmp_path,
    values,
    unambiguous_count,
    ambiguous_count,
):
    result = clean_table(pd.DataFrame({"date": values}), "unresolved", tmp_path)
    report = next(entry for entry in result.logs if entry.operation == "parse_date")
    summary = profile(result.dataframe, cleaning_logs=result.logs).cleaning_summary

    assert result.dataframe["date"].tolist() == values
    assert not pd.api.types.is_datetime64_any_dtype(result.dataframe["date"])
    assert report.flagged
    assert report.unambiguous_count == unambiguous_count
    assert report.ambiguous_count == ambiguous_count
    assert report.failed_to_parse_count == 0
    assert any(
        "DATE PARSING UNRESOLVED on date" in line
        and f"{unambiguous_count} unambiguous" in line
        and f"{ambiguous_count} ambiguous" in line
        for line in summary
    )


def test_unparseable_date_leftover_prevents_conversion_after_inference(tmp_path):
    values = [*_day_first_values(50), "03/04/2024", "not a date"]
    dataframe = pd.DataFrame({"date": values})

    result = clean_table(dataframe, "bad-date", tmp_path)
    report = next(entry for entry in result.logs if entry.operation == "parse_date")

    assert result.dataframe["date"].tolist() == values
    assert report.flagged
    assert report.failed_to_parse_count == 1
    assert report.inference == {
        "type": "INFERENCE",
        "convention": "day-first",
        "unambiguous_count": 50,
        "ambiguous_count_resolved": 1,
    }
    assert "1 value(s) failed date parsing" in (report.note or "")
