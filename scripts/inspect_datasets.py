from pathlib import Path

import pandas as pd

FILES = {
    "superstore": Path("data/raw/superstore.csv"),
    "hr": Path("data/raw/hr_attrition.csv"),
}

for name, path in FILES.items():
    try:
        df = pd.read_csv(path)
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")
    print(f"\n== {name}: {df.shape[0]} rows x {df.shape[1]} columns ==")
    print(df.dtypes.to_string())
    print("missing cells:", int(df.isna().sum().sum()))
