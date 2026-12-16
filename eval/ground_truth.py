"""Ground-truth answers, computed with plain pandas. I write these myself."""

from pathlib import Path
from typing import Any

import pandas as pd

RAW = Path("data/raw")


def _clean_currency_series(s: pd.Series) -> pd.Series:
    """Handle numeric values or currency strings like '$1,234.50' cleanly."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    cleaned = (
        s.astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="raise").astype(float)


def load_superstore() -> pd.DataFrame:
    df = pd.read_csv(RAW / "superstore.csv", encoding="latin-1")
    df.columns = [c.strip() for c in df.columns]

    # TODO: Confirm exact format (e.g., "%m/%d/%Y" or "%Y-%m-%d") from sample rows
    # and set format=... explicitly so day/month order is never guessed.
    if "Order Date" in df.columns:
        df["Order Date"] = pd.to_datetime(df["Order Date"], errors="raise")

    for col in ("Sales", "Profit"):
        if col in df.columns:
            df[col] = _clean_currency_series(df[col])

    return df


def q001(df: pd.DataFrame) -> float:
    """Total Sales across all orders."""
    return float(df["Sales"].sum())


def q002(df: pd.DataFrame) -> float:
    """Total Profit for the Technology category."""
    tech = df[df["Category"].astype(str).str.strip() == "Technology"]
    return float(tech["Profit"].sum())


def q003(df: pd.DataFrame) -> float:
    """Overall profit margin (%) = (sum(Profit) / sum(Sales)) * 100."""
    total_sales = float(df["Sales"].sum())
    if total_sales == 0.0:
        raise ValueError("Total Sales is zero; profit margin undefined.")
    total_profit = float(df["Profit"].sum())
    return (total_profit / total_sales) * 100.0


def q004(df: pd.DataFrame) -> int:
    """Count of unique Order IDs in the West region during calendar year 2017."""
    # TODO: Verify whether "in 2017" means Order Date year or Ship Date year.
    mask = (
        (df["Region"].astype(str).str.strip() == "West")
        & (df["Order Date"].dt.year == 2017)
    )
    return int(df.loc[mask, "Order ID"].nunique())


def q005(df: pd.DataFrame) -> None:
    """Unanswerable from Superstore columns alone (no churn/subscription definition)."""
    raise ValueError("Question q005 is intentionally unanswerable from this dataset.")


GROUND_TRUTH: dict[str, Any] = {
    "q001": q001,
    "q002": q002,
    "q003": q003,
    "q004": q004,
    "q005": q005,
}


if __name__ == "__main__":
    data = load_superstore()
    print(data.shape)
    print(data.columns.tolist())
    print("q001:", q001(data))
    print("q002:", q002(data))
    print("q003:", round(q003(data), 4))
    print("q004:", q004(data))