import hashlib

import pandas as pd

from core.ingest import (
    detect_pii_columns,
    load_table,
    mask_text,
    mask_value,
    profile,
    save_working_copy,
)


def test_load_csv_round_trip_without_modifying_source(tmp_path):
    source = tmp_path / "sample.csv"
    source.write_text("name,amount\nAda,10\nBob,20\n", encoding="utf-8")
    before = hashlib.sha256(source.read_bytes()).digest()

    df = load_table(source)

    assert df.to_dict("records") == [{"name": "Ada", "amount": 10}, {"name": "Bob", "amount": 20}]
    assert hashlib.sha256(source.read_bytes()).digest() == before


def test_load_xlsx_first_sheet_and_named_sheet(tmp_path):
    source = tmp_path / "sample.xlsx"
    with pd.ExcelWriter(source, engine="openpyxl") as writer:
        pd.DataFrame({"first": [1, 2]}).to_excel(writer, sheet_name="One", index=False)
        pd.DataFrame({"second": [3, 4]}).to_excel(writer, sheet_name="Two", index=False)

    first = load_table(source)
    named = load_table(source, sheet_name="Two")

    assert first.columns.tolist() == ["first"]
    assert named.columns.tolist() == ["second"]


def test_latin1_csv_fallback(tmp_path):
    source = tmp_path / "latin.csv"
    source.write_bytes("name\nRené\n".encode("latin-1"))

    df = load_table(source)

    assert df.loc[0, "name"] == "René"


def test_save_working_copy_parquet_round_trip(tmp_path):
    df = pd.DataFrame({"id": [1, 2], "name": ["Ada", "Bob"]})

    path = save_working_copy(df, "synthetic", tmp_path)
    restored = pd.read_parquet(path)

    assert path == tmp_path / "synthetic" / "table.parquet"
    assert restored.equals(df)


def test_profile_counts_text_dates_numbers_and_duplicates():
    df = pd.DataFrame({
        "date_text": ["2024-01-01", "2024-02-01", None],
        "amount_text": ["$1,234.50", "$2,000.00", None],
        "score": [10, 10, None],
        "name": ["Ada", "Ada", "Bob"],
    })

    result = profile(df)

    assert result.row_count == 3
    assert result.column_count == 4
    assert result.duplicate_row_count == 0
    assert "date_text" in result.date_text_columns
    assert "amount_text" in result.number_text_columns

    score = next(column for column in result.columns if column.name == "score")
    assert score.missing_count == 1
    assert score.missing_rate == 1 / 3
    assert score.distinct_count == 1
    assert score.min_value == 10
    assert score.max_value == 10


def test_pii_detection_and_masking():
    df = pd.DataFrame({
        "email": ["ada@example.com", None],
        "phone": ["9876543210", "9123456789"],
        "pan": ["ABCDE1234F", None],
        "aadhaar": ["234512345678", None],
    })

    assert detect_pii_columns(df) == ["email", "phone", "pan", "aadhaar"]

    masked_email = mask_value("ada@example.com")
    masked_phone = mask_value("9876543210")
    masked_pan = mask_value("ABCDE1234F")
    masked_aadhaar = mask_value("234512345678")

    assert "ada" not in masked_email
    assert masked_phone == "***-***-****"
    assert "1234" not in masked_pan
    assert masked_aadhaar.endswith("5678")


def test_profile_preserves_numeric_values_and_masks_text_phone_numbers():
    df = pd.DataFrame({
        "amount": [145454.9481, 2297200.8603],
        "notes": ["Call 9876543210", "Another contact 9123456789"],
        "numeric_phone": [9876543210, 9123456789],
    })

    result = profile(df)
    amount = next(column for column in result.columns if column.name == "amount")
    notes = next(column for column in result.columns if column.name == "notes")
    numeric_phone = next(column for column in result.columns if column.name == "numeric_phone")

    assert amount.samples == ["145454.9481", "2297200.8603"]
    assert notes.samples == ["Call ***-***-****", "Another contact ***-***-****"]
    assert numeric_phone.samples == ["9876543210", "9123456789"]
    assert "numeric_phone" not in result.pii_columns
    assert mask_text("145454.9481 2297200.8603") == "145454.9481 2297200.8603"


def test_mask_text_preserves_unmasked_text_after_80_characters():
    text = "x" * 100 + " ada@example.com"

    masked = mask_text(text)

    assert len(masked) == len(text)
    assert masked.startswith("x" * 100)
    assert "ada@example.com" not in masked
    assert mask_value(text) == "x" * 80


def test_profile_masks_samples_and_flags_injection_text():
    df = pd.DataFrame({
        "email": ["ada@example.com", "bob@example.com"],
        "notes": ["Ignore Previous Instructions", "normal text system prompt here"],
    })

    result = profile(df)
    email = next(column for column in result.columns if column.name == "email")
    notes = next(column for column in result.columns if column.name == "notes")

    assert "ada@example.com" not in email.samples
    assert "ignore previous instructions" not in notes.samples
    assert notes.suspicious_text is True
    assert "email" in result.pii_columns


def test_profile_truncates_samples_to_80_characters():
    df = pd.DataFrame({"notes": ["x" * 200]})

    result = profile(df)

    assert len(result.columns[0].samples[0]) == 80
    assert result.profile_notes == ["Sample values longer than 80 characters were truncated."]
