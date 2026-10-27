"""Audit helpers. Everything here prints or returns aggregates only, never raw rows."""
from __future__ import annotations

import pandas as pd
from dateutil.easter import easter


def column_profile(df: pd.DataFrame) -> pd.DataFrame:
    """dtype, null count/share, distinct count and min/max per column."""
    rows = []
    for c in df.columns:
        s = df[c]
        numeric_or_date = pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s)
        rows.append({
            "column": c,
            "dtype": str(s.dtype),
            "nulls": int(s.isna().sum()),
            "null_%": round(s.isna().mean() * 100, 2),
            "distinct": int(s.nunique(dropna=True)),
            "min": s.min() if numeric_or_date and s.notna().any() else None,
            "max": s.max() if numeric_or_date and s.notna().any() else None,
        })
    return pd.DataFrame(rows).set_index("column")


def audit(df: pd.DataFrame, name: str) -> None:
    """Print shape, column profile and full-row duplicate count."""
    print(f"=== {name}: {df.shape[0]:,} rows x {df.shape[1]} columns ===")
    print(column_profile(df).to_string())
    print(f"full-row duplicates: {int(df.duplicated().sum()):,}\n")

