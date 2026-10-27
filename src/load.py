"""Load the 7 raw parquet tables with light, documented normalisation."""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import pandas as pd

TABLES = ["articles", "lifecycle", "opening_times", "prices", "promotions", "sales", "stores"]

# Columns that hold dates, per table.
DATE_COLS = {
    "lifecycle": ["DATE_FROM", "DATE_TO"],
    "opening_times": ["DATE"],
    "prices": ["DATE_FROM", "DATE_TO"],
    "promotions": ["CONDITION_VALID_FROM", "CONDITION_VALID_TO"],
    "sales": ["BON_DATE"],
}

# Known naming issues in the raw files. Applied only if the column exists.
RENAMES = {
    "CURRENY": "CURRENCY",  # typo in the raw `prices` table
    "UNIT_ID": "UNIT",      # `sales` unit column; one name is used everywhere downstream
}


def data_dir(path: str | Path | None = None) -> Path:
    """Resolve the raw-data folder: argument > $DATA_DIR > ../data/raw > data/raw."""
    if path is not None:
        return Path(path)
    if os.environ.get("DATA_DIR"):
        return Path(os.environ["DATA_DIR"])
    for candidate in (Path("../data/raw"), Path("data/raw")):
        if candidate.exists():
            return candidate
    return Path("data/raw")


def load_table(name: str, path: str | Path | None = None) -> pd.DataFrame:
    """Read one table. Strips column whitespace, fixes known names, parses dates."""
    file = data_dir(path) / f"{name}.parquet"
    if not file.exists():
        raise FileNotFoundError(f"{file} not found. Put the raw parquet files in data/raw/.")
    df = pd.read_parquet(file)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns={k: v for k, v in RENAMES.items() if k in df.columns})
    for col in DATE_COLS.get(name, []):
        if col in df.columns and not pd.api.types.is_datetime64_any_dtype(df[col]):
            before = df[col].isna().sum()
            df[col] = pd.to_datetime(df[col], errors="coerce")
            created = int(df[col].isna().sum() - before)
            if created:
                warnings.warn(f"{name}.{col}: {created} values could not be parsed as dates (-> NaT)")
    return df


def load_all(path: str | Path | None = None) -> dict[str, pd.DataFrame]:
    """Read all 7 tables into a dict keyed by table name."""
    return {name: load_table(name, path) for name in TABLES}
