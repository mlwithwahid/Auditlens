"""Ground-truth answers, computed with plain pandas. Checked by hand against Excel."""

from pathlib import Path
from typing import Any

import pandas as pd

RAW = Path("data/raw")

# TODO: set after checking the file, for example "%m/%d/%Y" or "%Y-%m-%d".
# None lets pandas infer the format, which can guess day/month order wrongly.
ORDER_DATE_FORMAT: str | None = None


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


def _is(series: pd.Series, value: str) -> pd.Series:
    """True where the text in a column equals value (ignoring stray spaces)."""
    return series.astype(str).str.strip() == value


def load_superstore() -> pd.DataFrame:
    df = pd.read_csv(RAW / "superstore.csv", encoding="latin-1")
    df.columns = [c.strip() for c in df.columns]
    df["Order Date"] = pd.to_datetime(df["Order Date"], format=ORDER_DATE_FORMAT, errors="raise")
    for col in ("Sales", "Profit"):
        df[col] = _clean_currency_series(df[col])
    return df


def load_hr() -> pd.DataFrame:
    df = pd.read_csv(RAW / "hr_attrition.csv", encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    return df


# ---------- Superstore ----------


def q001(df: pd.DataFrame) -> float:
    """Total Sales across all orders."""
    return float(df["Sales"].sum())


def q002(df: pd.DataFrame) -> float:
    """Total Profit for the Technology category."""
    return float(df[_is(df["Category"], "Technology")]["Profit"].sum())


def q003(df: pd.DataFrame) -> float:
    """Overall profit margin (%) = sum(Profit) / sum(Sales) * 100."""
    total_sales = float(df["Sales"].sum())
    if total_sales == 0.0:
        raise ValueError("Total Sales is zero; profit margin undefined.")
    return float(df["Profit"].sum()) / total_sales * 100.0


def q004(df: pd.DataFrame) -> int:
    """Unique Order IDs in the West region, by Order Date year 2017."""
    mask = _is(df["Region"], "West") & (df["Order Date"].dt.year == 2017)
    return int(df.loc[mask, "Order ID"].nunique())


def q006(df: pd.DataFrame) -> int:
    """Calendar year (by Order Date) with the highest total Sales."""
    by_year = df.groupby(df["Order Date"].dt.year)["Sales"].sum()
    return int(by_year.idxmax())


def q007(df: pd.DataFrame) -> float:
    """Percentage growth in total Sales from 2016 to 2017 (by Order Date year)."""
    by_year = df.groupby(df["Order Date"].dt.year)["Sales"].sum()
    return float((by_year[2017] - by_year[2016]) / by_year[2016] * 100.0)


def q008(df: pd.DataFrame) -> str:
    """Sub-Category with the highest total Profit."""
    return str(df.groupby("Sub-Category")["Profit"].sum().idxmax())


def q009(df: pd.DataFrame) -> int:
    """Number of rows with negative Profit."""
    return int((df["Profit"] < 0).sum())


def q010(df: pd.DataFrame) -> int:
    """Number of unique customers (Customer ID)."""
    return int(df["Customer ID"].nunique())


# ---------- HR attrition ----------


def h001(df: pd.DataFrame) -> int:
    """Number of employees (rows)."""
    return int(len(df))


def h002(df: pd.DataFrame) -> float:
    """Median Age."""
    return float(df["Age"].median())


def h003(df: pd.DataFrame) -> float:
    """Percentage of employees with Attrition = Yes."""
    return float(_is(df["Attrition"], "Yes").mean() * 100.0)


def h004(df: pd.DataFrame) -> float:
    """Average MonthlyIncome in the Sales department."""
    return float(df[_is(df["Department"], "Sales")]["MonthlyIncome"].mean())


def h005(df: pd.DataFrame) -> str:
    """JobRole with the highest average MonthlyIncome."""
    return str(df.groupby("JobRole")["MonthlyIncome"].mean().idxmax())


def h006(df: pd.DataFrame) -> int:
    """Employees with OverTime = Yes and Attrition = Yes."""
    mask = _is(df["OverTime"], "Yes") & _is(df["Attrition"], "Yes")
    return int(mask.sum())


def h007(df: pd.DataFrame) -> float:
    """Average YearsAtCompany for employees with Attrition = Yes."""
    return float(df[_is(df["Attrition"], "Yes")]["YearsAtCompany"].mean())


def h008(df: pd.DataFrame) -> float:
    """Percentage with Attrition = Yes in Research & Development."""
    rnd = df[_is(df["Department"], "Research & Development")]
    return float(_is(rnd["Attrition"], "Yes").mean() * 100.0)


# Unanswerable (q005, h009) and ambiguous (h010) questions have no ground-truth function.
GROUND_TRUTH: dict[str, Any] = {
    "q001": q001,
    "q002": q002,
    "q003": q003,
    "q004": q004,
    "q006": q006,
    "q007": q007,
    "q008": q008,
    "q009": q009,
    "q010": q010,
}

GROUND_TRUTH_HR: dict[str, Any] = {
    "h001": h001,
    "h002": h002,
    "h003": h003,
    "h004": h004,
    "h005": h005,
    "h006": h006,
    "h007": h007,
    "h008": h008,
}


if __name__ == "__main__":
    superstore = load_superstore()
    for qid, fn in GROUND_TRUTH.items():
        print(qid, fn(superstore))
    hr = load_hr()
    for qid, fn in GROUND_TRUTH_HR.items():
        print(qid, fn(hr))
