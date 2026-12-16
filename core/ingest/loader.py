from pathlib import Path

import pandas as pd


def load_table(path: str | Path, sheet_name: str | int | None = None) -> pd.DataFrame:
    """Load a CSV or XLSX table without modifying the source file."""
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".csv":
        try:
            return pd.read_csv(source, encoding="utf-8")
        except UnicodeDecodeError:
            return pd.read_csv(source, encoding="latin-1")
    if suffix == ".xlsx":
        sheet = 0 if sheet_name is None else sheet_name
        return pd.read_excel(source, sheet_name=sheet, engine="openpyxl")
    raise ValueError(f"Unsupported table format: {suffix or '(no extension)'}")


def save_working_copy(df: pd.DataFrame, dataset_id: str, work_dir: str | Path) -> Path:
    """Write a table to <work_dir>/<dataset_id>/table.parquet and return its path."""
    destination = Path(work_dir) / dataset_id / "table.parquet"
    destination.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(destination, engine="pyarrow", index=False)
    return destination
