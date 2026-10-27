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


def overlap_mask(df: pd.DataFrame, keys: list[str], start: str, end: str) -> pd.Series:
    """True for rows whose [start, end] range overlaps the previous range of the same keys."""
    d = df.sort_values(keys + [start])
    prev_end = d.groupby(keys)[end].shift()
    return (d[start] <= prev_end).reindex(df.index)


def classify_overlaps(df: pd.DataFrame, keys: list[str], start: str, end: str, price: str) -> pd.Series:
    """Classify each overlapping range vs. the previous one. Returns aggregate counts."""
    d = df.sort_values(keys + [start]).copy()
    g = d.groupby(keys)
    prev_end, prev_start, prev_price = g[end].shift(), g[start].shift(), g[price].shift()
    ov = d[start] <= prev_end
    cats = pd.Series("no overlap", index=d.index)
    same_range = (d[start] == prev_start) & (d[end] == prev_end)
    same_start = d[start] == prev_start
    nested = d[end] <= prev_end
    same_price = d[price] == prev_price
    cats[ov] = "partial overlap (chained ranges)"
    cats[ov & nested] = "nested in previous range"
    cats[ov & same_start] = "same start as previous"
    cats[ov & same_range] = "same range as previous"
    out = pd.crosstab(cats[ov].rename("overlap type"),
                      same_price[ov].map({True: "same price", False: "different price"}).rename("price vs previous"))
    return out.assign(total=out.sum(axis=1))


def legal_closure_dates(years) -> pd.DataFrame:
    """Days on which shops >200 m2 must be closed (Act 223/2016), plus 24 Dec (closed from noon)."""
    rows = []
    for y in years:
        fixed = {
            (1, 1): "New Year's Day", (5, 8): "Victory Day", (9, 28): "Statehood Day",
            (10, 28): "Independent Czechoslovak State Day", (12, 25): "Christmas Day",
            (12, 26): "St. Stephen's Day",
        }
        for (m, d), label in fixed.items():
            rows.append({"date": pd.Timestamp(y, m, d), "holiday": label, "type": "full closure"})
        rows.append({"date": pd.Timestamp(easter(y)) + pd.Timedelta(days=1), "holiday": "Easter Monday", "type": "full closure"})
        rows.append({"date": pd.Timestamp(y, 12, 24), "holiday": "Christmas Eve", "type": "closed from noon"})
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def interval_lookup(left: pd.DataFrame, right: pd.DataFrame, by: list[str], date: str,
                    start: str, end: str, take: list[str] | None = None) -> pd.DataFrame:
    """For every left row, find the right-hand range [start, end] that covers left[date].

    Right ranges must not overlap per `by` (check with `overlap_mask` first).
    Returns a frame aligned to left.index with a boolean `covered` column plus the `take` columns.
    """
    take = take or []
    l = left[by + [date]].copy()
    l["_i"] = range(len(l))
    l[date] = l[date].astype("datetime64[us]")
    l = l.sort_values(date)
    r = right[by + [start, end] + take].copy()
    r[start] = r[start].astype("datetime64[us]")
    r[end] = r[end].astype("datetime64[us]")
    r = r.sort_values(start)
    m = pd.merge_asof(l, r, left_on=date, right_on=start, by=by, direction="backward")
    m["covered"] = m[end].notna() & (m[date] <= m[end])
    if take:
        m[take] = m[take].astype(object).where(m["covered"])
    m = m.sort_values("_i")
    m.index = left.index
    return m[["covered"] + take]


def key_coverage(child: pd.DataFrame, parent: pd.DataFrame, child_cols: list[str],
                 parent_cols: list[str] | None = None) -> float:
    """Share of distinct child keys that exist in the parent table."""
    parent_cols = parent_cols or child_cols
    c = child[child_cols].drop_duplicates()
    p = parent[parent_cols].drop_duplicates()
    p.columns = child_cols
    m = c.merge(p, on=child_cols, how="left", indicator=True)
    return float((m["_merge"] == "both").mean())
