"""Ground-truth answers, computed with plain pandas. I write these myself."""
from pathlib import Path

import pandas as pd

RAW = Path("data/raw")


def load_superstore() -> pd.DataFrame:
    df = pd.read_csv(RAW / "superstore.csv", encoding="latin-1")
    # TODO: check the date format in your file, then parse it explicitly.
    return df


def q001(df: pd.DataFrame) -> float:
    # TODO: write this yourself.
    raise NotImplementedError


if __name__ == "__main__":
    data = load_superstore()
    print(data.shape)
    print(data.columns.tolist())
