import json
from datetime import datetime
from decimal import Decimal

import pandas as pd

from scripts.make_messy import (
    CATEGORICAL_COLUMNS,
    PROMPT_INJECTION,
    generate_variants,
)


def _write_synthetic_inputs(directory):
    superstore = pd.DataFrame(
        {
            "Order Date": ["01/02/2017"] * 20,
            "Sales": [1234.5 + row for row in range(20)],
            "Profit": [100.125 - row for row in range(20)],
            "Category": ["Technology", "Furniture"] * 10,
            "Region": ["West", "East"] * 10,
            "Ship Mode": ["First Class"] * 20,
            "Customer Name": ["Example Customer"] * 20,
            "Product Name": [f"Product {row}" for row in range(20)],
            "Quantity": [row + 1 for row in range(20)],
            "Discount": [row / 100 for row in range(20)],
        }
    )
    hr = pd.DataFrame(
        {
            "Department": ["Sales", "Human Resources"] * 10,
            "JobRole": ["Sales Executive", "Manager"] * 10,
            "Attrition": ["Yes", "No"] * 10,
            "OverTime": ["Yes", "No"] * 10,
            "BusinessTravel": ["Travel_Rarely"] * 20,
            "Gender": ["Female", "Male"] * 10,
            "DailyRate": [100 + row for row in range(20)],
        }
    )
    superstore_path = directory / "superstore.csv"
    hr_path = directory / "hr.csv"
    superstore.to_csv(superstore_path, index=False)
    hr.to_csv(hr_path, index=False)
    return superstore_path, hr_path, superstore, hr


def _transformation(variant, name):
    return next(
        transformation
        for transformation in variant["transformations"]
        if transformation["name"] == name
    )


def test_same_seed_reproduces_variants_and_manifest(tmp_path):
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    superstore_path, hr_path, _, _ = _write_synthetic_inputs(input_dir)
    output_a = tmp_path / "output-a"
    output_b = tmp_path / "output-b"

    generate_variants(
        superstore_path=superstore_path,
        hr_path=hr_path,
        output_dir=output_a,
        seed=42,
    )
    generate_variants(
        superstore_path=superstore_path,
        hr_path=hr_path,
        output_dir=output_b,
        seed=42,
    )

    for filename in (
        "superstore_format_noise.csv",
        "superstore_with_missing.csv",
        "hr_format_noise.csv",
        "hr_with_missing.csv",
        "manifest.json",
    ):
        assert (output_a / filename).read_bytes() == (output_b / filename).read_bytes()


def test_raw_inputs_are_never_modified(tmp_path):
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    superstore_path, hr_path, _, _ = _write_synthetic_inputs(input_dir)
    raw_bytes = {
        superstore_path: superstore_path.read_bytes(),
        hr_path: hr_path.read_bytes(),
    }

    generate_variants(
        superstore_path=superstore_path,
        hr_path=hr_path,
        output_dir=tmp_path / "messy",
    )

    assert {path: path.read_bytes() for path in raw_bytes} == raw_bytes


def test_manifest_counts_match_generated_synthetic_data(tmp_path):
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    superstore_path, hr_path, original_superstore, original_hr = _write_synthetic_inputs(
        input_dir
    )
    output_dir = tmp_path / "messy"
    manifest = generate_variants(
        superstore_path=superstore_path,
        hr_path=hr_path,
        output_dir=output_dir,
        seed=42,
    )

    for dataset, original in (
        ("superstore", original_superstore),
        ("hr", original_hr),
    ):
        variant = manifest["variants"][f"{dataset}_format_noise"]
        output = pd.read_csv(output_dir / variant["file"])
        categorical = _transformation(
            variant,
            "categorical_whitespace_and_case_noise",
        )
        measured_category_changes = {}
        for column in CATEGORICAL_COLUMNS[dataset]:
            changed = original[column].astype(str) != output[column].astype(str)
            measured_category_changes[column] = int(changed.sum())
            assert (
                measured_category_changes[column]
                == categorical["by_column"][column]["cells_changed"]
            )
            assert (
                original.loc[changed, column].astype(str).str.strip().str.casefold()
                == output.loc[changed, column].astype(str).str.strip().str.casefold()
            ).all()
        assert categorical["cells_changed"] == sum(measured_category_changes.values())

        header_change = _transformation(variant, "trailing_spaces_in_headers")
        assert header_change["cells_changed"] == sum(
            column.endswith(" ") for column in output.columns
        ) == 2

        if dataset == "superstore":
            date_change = _transformation(variant, "order_date_text_format")
            dates = output["Order Date"].astype(str)
            changed_dates = dates.str.match(r"\d{2}-[A-Z][a-z]{2}-\d{4}")
            assert date_change["cells_changed"] == int(changed_dates.sum())
            assert date_change["rows_changed"] == int(changed_dates.sum())
            for row, (original_date, messy_date) in enumerate(
                zip(original["Order Date"], dates, strict=True)
            ):
                date_format = "%d-%b-%Y" if changed_dates.iloc[row] else "%m/%d/%Y"
                assert datetime.strptime(original_date, "%m/%d/%Y").date() == (
                    datetime.strptime(messy_date, date_format).date()
                )
            currency = _transformation(variant, "currency_text_format")
            currency_rows = output["Sales"].astype(str).str.startswith("$")
            currency_cells = sum(
                output[column].astype(str).str.startswith("$").sum()
                for column in ("Sales", "Profit")
            )
            assert currency["rows_changed"] == int(currency_rows.sum())
            assert currency["cells_changed"] == currency_cells
            for column in ("Sales", "Profit"):
                for original_value, messy_value in zip(
                    original[column],
                    output[column].astype(str),
                    strict=True,
                ):
                    normalized = messy_value.removeprefix("$").replace(",", "")
                    assert Decimal(str(original_value)) == Decimal(normalized)
            injection = _transformation(variant, "prompt_injection_in_free_text")
            assert injection["cells_changed"] == int(
                output["Product Name"].eq(PROMPT_INJECTION).sum()
            ) == 1

        missing_variant = manifest["variants"][f"{dataset}_with_missing"]
        missing_output = pd.read_csv(output_dir / missing_variant["file"])
        missing = _transformation(
            missing_variant,
            "non_key_numeric_values_missing",
        )
        missing_count = int(
            missing_output.isna().sum().sum() - output.isna().sum().sum()
        )
        missing_rows = int(
            (missing_output.isna() & ~output.isna()).any(axis=1).sum()
        )
        newly_missing = missing_output.isna() & ~output.isna()
        assert missing["cells_changed"] == missing_count
        assert missing["rows_changed"] == missing_rows
        assert set(missing_output.columns[newly_missing.any()]) <= set(
            missing["eligible_columns"]
        )

    assert manifest["variants"]["superstore_format_noise"]["rows"] == len(
        original_superstore
    )
    assert manifest["variants"]["hr_format_noise"]["rows"] == len(original_hr)
    assert json.loads((output_dir / "manifest.json").read_text(encoding="utf-8")) == manifest
