"""Audit helpers. Output is aggregates plus a few capped example rows (switch off with show_examples=False)."""
from __future__ import annotations

import pandas as pd
from dateutil.easter import easter

# A null range end is read as "ongoing" (open-ended) by every helper below.
_FAR = pd.Timestamp("2262-01-01")


def column_profile(df: pd.DataFrame) -> pd.DataFrame:
    """dtype, null count/share, distinct count and min/max per column."""
    rows = []
    for c in df.columns:
        s = df[c]
        numeric_or_date = (
            pd.api.types.is_numeric_dtype(s)
            or pd.api.types.is_datetime64_any_dtype(s)
        )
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
    print(f"Full-row duplicates: {int(df.duplicated().sum()):,}\n")


def audit_consistency(df, unique_cols=None, id_mappings=None, name_mappings=None,
                      max_examples=5, show_examples=True) -> pd.DataFrame:
    """Consistency checks. Prints a short PASS/WARNING report (at most `max_examples` examples
    per check, none if show_examples=False) and returns one row per check."""
    unique_cols, id_mappings, name_mappings = unique_cols or [], id_mappings or [], name_mappings or []
    requested = unique_cols + [c for pair in id_mappings + name_mappings for c in pair]
    missing = sorted(set(requested) - set(df.columns))
    if missing:
        raise ValueError(f"Columns not found in DataFrame: {missing}")
    if not requested:
        print("No checks configured.")
        return pd.DataFrame()

    rows = []

    def report(kind, label, n_bad, n_total, examples):
        status = "PASS" if n_bad == 0 else "WARNING"
        print(f"[{status}] {kind}: {label} ({n_bad:,} of {n_total:,} problematic)")
        if n_bad and show_examples:
            print(f"        e.g. {examples[:max_examples]}")
        rows.append({"check": kind, "columns": label, "problems": n_bad,
                     "checked": n_total, "status": status})

    for col in unique_cols:
        s = df[col]
        dup = s[s.notna() & s.duplicated(keep=False)].drop_duplicates()
        report("unique", col, len(dup), s.nunique(), dup.tolist())
        if s.isna().any():
            print(f"        note: {int(s.isna().sum()):,} null values in {col}")

    for kind, pairs in (("id mapping", id_mappings), ("name mapping", name_mappings)):
        for src, tgt in pairs:
            counts = df.groupby(src)[tgt].nunique()
            bad = counts[counts > 1]
            ex = []
            if len(bad) and show_examples:
                sub = df[df[src].isin(bad.index[:max_examples])][[src, tgt]].drop_duplicates()
                ex = list(sub.groupby(src)[tgt].agg(list).items())
            report(kind, f"{src} -> {tgt}", len(bad), len(counts), ex)
    return pd.DataFrame(rows)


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


def _prev_max_end(d: pd.DataFrame, keys: list[str], end: str) -> pd.Series:
    """Latest end among ALL earlier ranges of the same key (d sorted by key + start).

    Comparing only with the immediately previous row misses overlaps with an earlier, longer range.
    """
    g = [d[k] for k in keys]
    return d[end].fillna(_FAR).groupby(g).cummax().groupby(g).shift()


def overlap_mask(df: pd.DataFrame, keys: list[str], start: str, end: str) -> pd.Series:
    """True for rows whose [start, end] range overlaps the previous range of the same keys."""
    d = df.sort_values(keys + [start])
    return (d[start] <= _prev_max_end(d, keys, end)).reindex(df.index)


def classify_overlaps(df: pd.DataFrame, keys: list[str], start: str, end: str, price: str) -> pd.Series:
    """Classify each overlapping range vs. the previous one. Returns aggregate counts."""
    d = df.sort_values(keys + [start]).copy()
    d["_end"] = d[end].fillna(_FAR)
    g = d.groupby(keys)
    prev_end, prev_start, prev_price = _prev_max_end(d, keys, end), g[start].shift(), g[price].shift()
    ov = d[start] <= prev_end
    cats = pd.Series("no overlap", index=d.index)
    same_range = (d[start] == prev_start) & (d["_end"] == prev_end)
    same_start = d[start] == prev_start
    nested = d["_end"] <= prev_end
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
    r[end] = r[end].fillna(_FAR).astype("datetime64[us]")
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


def _show(frame: pd.DataFrame, max_rows: int, show: bool) -> None:
    """Print at most `max_rows` example rows (nothing if show is False)."""
    if show and len(frame):
        print(frame.head(max_rows).to_string(index=False))
        if len(frame) > max_rows:
            print(f"  ... showing {max_rows} of {len(frame):,}")


def audit_date_ranges(df: pd.DataFrame, keys: list[str], start: str, end: str, name: str,
                      value: str | None = None, max_rows: int = 10, show_examples: bool = True) -> dict:
    """Standard checks for a table of validity ranges (lifecycle, prices, promotions).

    Checks: end before start, open-ended rows, exact duplicate rows, overlapping ranges per key
    (with the number of affected values per key column) and, optionally, non-positive values.
    Prints at most `max_rows` example rows per finding; returns the counts as a dict.
    """
    print("=" * 60)
    print(f"{name.upper()}: DATE-RANGE CHECKS ({start} .. {end})")
    print("=" * 60)
    res: dict = {}

    invalid = df[start].notna() & df[end].notna() & (df[end] < df[start])
    res["end_before_start"] = int(invalid.sum())
    if res["end_before_start"]:
        print(f"[WARNING] {res['end_before_start']:,} ranges end before they start.")
        _show(df.loc[invalid, keys + [start, end]], max_rows, show_examples)
    else:
        print("[PASS] No range ends before it starts.")

    res["open_ended"] = int(df[end].isna().sum())
    if res["open_ended"]:
        print(f"[INFO] {res['open_ended']:,} rows have no {end}: treated as ongoing (open-ended).")
    else:
        print(f"[PASS] No missing {end} values.")

    res["exact_duplicates"] = int(df.duplicated().sum())
    if res["exact_duplicates"]:
        print(f"[WARNING] {res['exact_duplicates']:,} exact duplicate rows.")
        _show(df.loc[df.duplicated(keep=False)].sort_values(keys + [start]), max_rows, show_examples)
    else:
        print("[PASS] No exact duplicate rows.")

    ov = overlap_mask(df, keys, start, end)
    res["overlapping"] = int(ov.sum())
    if res["overlapping"]:
        print(f"[WARNING] {res['overlapping']:,} of {len(df):,} rows ({ov.mean():.2%}) overlap the previous range of the same key.")
        for k in keys:
            print(f"  {k}: {df.loc[ov, k].nunique():,} of {df[k].nunique():,} values affected")
        cols = keys + [start, end] + ([value] if value else [])
        _show(df.loc[ov, cols].sort_values(keys + [start]), max_rows, show_examples)
    else:
        print("[PASS] No overlapping ranges.")

    if value:
        bad = df[value].notna() & (df[value] <= 0)
        res["nonpositive_value"] = int(bad.sum())
        if res["nonpositive_value"]:
            print(f"[WARNING] {res['nonpositive_value']:,} rows have {value} <= 0.")
            _show(df.loc[bad, keys + [start, end, value]], max_rows, show_examples)
        else:
            print(f"[PASS] All non-missing {value} values are positive.")
    return res
