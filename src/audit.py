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


def overview(tables: dict[str, pd.DataFrame], keys: dict[str, list[str]], date_cols: dict[str, list[str]]) -> pd.DataFrame:
    """One row per table: size, memory, declared key, key uniqueness and date span."""
    out = []
    for name, df in tables.items():
        key = [k for k in keys.get(name, []) if k in df.columns]
        dates = [c for c in date_cols.get(name, []) if c in df.columns]
        out.append({
            "table": name,
            "rows": len(df),
            "columns": df.shape[1],
            "memory_MB": round(df.memory_usage(deep=True).sum() / 1e6, 1),
            "assumed_key": " + ".join(key) if key else "-",
            "key_is_unique": (not df.duplicated(key).any()) if key else None,
            "date_from": min(df[c].min() for c in dates) if dates else None,
            "date_to": max(df[c].max() for c in dates) if dates else None,
        })
    return pd.DataFrame(out).set_index("table")
