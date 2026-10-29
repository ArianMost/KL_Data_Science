"""Join and clean the 7 raw tables into one consolidated, model-ready dataset.

Grain of the result: one row per (STORE_ID, ARTICLE_ID, DATE).

Pipeline (each step logs rows before/after so the notebook can document it):
    prepare_sales -> add_zero_rows -> add_stores -> add_opening -> add_lifecycle
    -> add_prices -> add_promotions -> finalize -> validate

Run from the shell:  python -m src.build_dataset [--data-dir DIR] [--out FILE] [--no-zeros]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .audit import interval_lookup, overlap_mask
from .load import load_all

KEY = ["STORE_ID", "ARTICLE_ID", "DATE"]
_TRUE = {"1", "1.0", "true", "t", "y", "yes", "j", "ja"}
_FAR_FUTURE = pd.Timestamp("2262-01-01")


# ----------------------------------------------------------------------------- helpers
def _as_bool(s: pd.Series) -> pd.Series:
    """Robust conversion of flag columns (bool / 0-1 / 'Y'-'N' / strings) to nullable boolean."""
    if pd.api.types.is_bool_dtype(s):
        return s.astype("boolean")
    if pd.api.types.is_numeric_dtype(s):
        out = (s == 1).astype("boolean")
    else:
        out = s.astype("string").str.strip().str.lower().isin(_TRUE).astype("boolean")
    out[s.isna()] = pd.NA
    return out


def _log(log: list, step: str, rule: str, before: int, after: int, note: str = "") -> None:
    log.append({"step": step, "rule": rule, "rows_before": before, "rows_after": after, "note": note})


def _ns(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).astype("datetime64[ns]")


def expand_ranges(df: pd.DataFrame, keys: list[str], start: str, end: str,
                  lo: pd.Timestamp, hi: pd.Timestamp, extra: list[str] | None = None,
                  max_rows: int = 50_000_000) -> pd.DataFrame:
    """Turn [start, end] ranges into one row per day (clipped to [lo, hi]). Column `DATE` is added."""
    extra = extra or []
    d = df[keys + [start, end] + extra].copy()
    d[start] = d[start].clip(lower=lo)
    d[end] = d[end].fillna(hi).clip(upper=hi)
    lengths = ((d[end] - d[start]).dt.days + 1).clip(lower=0).to_numpy()
    n = int(lengths.sum())
    if n > max_rows:
        raise MemoryError(f"Range expansion would create {n:,} rows (limit {max_rows:,}). "
                          "Lower the date window or build with add_zeros=False.")
    idx = np.repeat(np.arange(len(d)), lengths)
    offsets = np.arange(n) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    out = d.iloc[idx][keys + extra].reset_index(drop=True)
    starts = pd.DatetimeIndex(d[start].to_numpy().repeat(lengths))
    out["DATE"] = (starts + pd.to_timedelta(offsets, unit="D")).astype("datetime64[ns]")
    return out


# ----------------------------------------------------------------------------- steps
def prepare_sales(sales: pd.DataFrame, articles: pd.DataFrame, log: list,
                  on_duplicates: str = "sum") -> pd.DataFrame:
    """Observed sales at store x article x day, enriched with ARTICLE_ID and category columns.

    Duplicate store/article/day rows are summed (on_duplicates="sum") or rejected ("error"). The log
    states how many duplicates are identical copies, because summing those would double count.
    """
    s = sales.rename(columns={"BON_DATE": "DATE"}).copy()
    s["DATE"] = _ns(s["DATE"]).dt.normalize()
    n0 = len(s)

    dup = int(s.duplicated(["STORE_ID", "KL_ARTICLE_ID", "DATE"]).sum())
    exact = int(s.duplicated().sum())  # same key AND same values in every column: possible repeated export
    if dup and on_duplicates == "error":
        raise ValueError(f"{dup:,} duplicate store/article/day rows ({exact:,} identical copies). "
                         "Inspect them, then rebuild with on_duplicates='sum'.")
    if dup:  # summing is only right if the rows are additive parts of one day (e.g. BON_DATE had a time of day)
        s = s.groupby(["STORE_ID", "KL_ARTICLE_ID", "DATE"], as_index=False, observed=True).agg(
            QUANTITY=("QUANTITY", "sum"), ARTICLE_NAME=("ARTICLE_NAME", "first"), UNIT=("UNIT", "first"))
    _log(log, "1 sales spine", "rename BON_DATE->DATE, normalise to day; aggregate duplicates if any",
         n0, len(s), (f"{dup:,} duplicate store/article/day rows summed, of which {exact:,} are identical copies of another row "
          "(if these are repeated exports, summing inflates sales: check before trusting)") if dup
         else "already unique, nothing aggregated")

    dim = articles.drop_duplicates()
    if not dim["KL_ARTICLE_ID"].is_unique or not dim["ARTICLE_ID"].is_unique:
        raise ValueError("articles is not unique on ARTICLE_ID / KL_ARTICLE_ID: bridge is not 1:1")
    attrs = [c for c in dim.columns if c != "ARTICLE_NAME"]
    n1 = len(s)
    s = s.merge(dim[attrs], on="KL_ARTICLE_ID", how="left", validate="many_to_one")
    miss = int(s["ARTICLE_ID"].isna().sum())
    _log(log, "2 + articles", "left join on KL_ARTICLE_ID (adds ARTICLE_ID, category columns)",
         n1, len(s), f"{miss:,} rows without a matching article" if miss else "all rows matched")
    assert len(s) == n1, "articles join changed the row count"
    return s


def add_zero_rows(df: pd.DataFrame, articles: pd.DataFrame, lifecycle: pd.DataFrame,
                  opening: pd.DataFrame, log: list, max_rows: int = 50_000_000,
                  skip_empty_store_days: bool = True) -> pd.DataFrame:
    """Add explicit zero-sales rows for days where the article was listed, orderable and the store open.

    `sales` only contains rows where something was sold. An absent row on a day the article was
    open, listed and orderable is read as ZERO RECORDED SALES and made explicit (IS_ZERO_FILLED = True).
    This is not proof of zero demand: without stock data a stockout looks identical. Absent rows on
    closed or unlisted days are NOT added, so closed days are gaps in the daily series.

    skip_empty_store_days: an open store-day with NO sales row for ANY article is more likely a reporting
    outage or an unrecorded closure than a day of zero demand everywhere, so no zeros are created there.
    The number of skipped store-days is logged.
    """
    n0 = len(df)
    df = df.assign(IS_ZERO_FILLED=False)
    lo, hi = df["DATE"].min(), df["DATE"].max()

    lc = lifecycle[_as_bool(lifecycle["IS_ORDERABLE"]).fillna(False).to_numpy(dtype=bool)]
    lc = lc[lc["ARTICLE_ID"].isin(df["ARTICLE_ID"].unique())]
    grid = expand_ranges(lc, ["STORE_ID", "ARTICLE_ID"], "DATE_FROM", "DATE_TO", lo, hi, max_rows=max_rows)
    open_days = opening.loc[_as_bool(opening["IS_OPEN"]).fillna(False).to_numpy(dtype=bool), ["STORE_ID", "DATE"]].copy()
    open_days["DATE"] = _ns(open_days["DATE"])
    grid = grid.merge(open_days.drop_duplicates(), on=["STORE_ID", "DATE"], how="inner")
    grid = grid.drop_duplicates(KEY)

    skipped_sd = skipped_rows = 0
    if skip_empty_store_days:
        sold = df[["STORE_ID", "DATE"]].drop_duplicates()
        keep = grid.merge(sold, on=["STORE_ID", "DATE"], how="left", indicator=True)["_merge"].eq("both").to_numpy()
        skipped_rows = int((~keep).sum())
        skipped_sd = len(grid.loc[~keep, ["STORE_ID", "DATE"]].drop_duplicates())
        grid = grid.loc[keep]

    m = grid.merge(df[KEY], on=KEY, how="left", indicator=True)
    zeros = m.loc[m["_merge"] == "left_only", KEY]

    dim = articles.drop_duplicates()
    zeros = zeros.merge(dim, on="ARTICLE_ID", how="left", validate="many_to_one")
    unit = df.drop_duplicates("ARTICLE_ID").set_index("ARTICLE_ID")["UNIT"]
    zeros["UNIT"] = zeros["ARTICLE_ID"].map(unit)
    zeros["QUANTITY"] = 0.0
    zeros["IS_ZERO_FILLED"] = True

    out = pd.concat([df, zeros[df.columns]], ignore_index=True)
    _log(log, "3 + zero-sales rows",
         "add rows for open, listed, orderable store-days without a sales row (QUANTITY = 0)",
         n0, len(out), f"{len(zeros):,} zero rows added ({len(zeros) / len(out):.1%} of final rows); "
         + (f"{skipped_sd:,} open store-days with no sales for any article skipped ({skipped_rows:,} candidate rows)"
            if skip_empty_store_days else "empty store-days NOT skipped"))
    return out


def add_stores(df: pd.DataFrame, stores: pd.DataFrame, log: list) -> pd.DataFrame:
    n0 = len(df)
    out = df.merge(stores.drop_duplicates(), on="STORE_ID", how="left", validate="many_to_one")
    miss = int(out["SALES_AREA"].isna().sum()) if "SALES_AREA" in out else 0
    _log(log, "4 + stores", "left join on STORE_ID", n0, len(out), f"{miss:,} rows without store attributes")
    assert len(out) == n0, "stores join changed the row count"
    return out


def add_opening(df: pd.DataFrame, opening: pd.DataFrame, log: list) -> pd.DataFrame:
    n0 = len(df)
    o = opening[["STORE_ID", "DATE", "IS_OPEN", "OPEN_FROM", "OPEN_TO"]].copy()
    o["DATE"] = _ns(o["DATE"])
    out = df.merge(o, on=["STORE_ID", "DATE"], how="left", validate="many_to_one")
    out["IS_OPEN"] = _as_bool(out["IS_OPEN"])
    _log(log, "5 + opening times", "left join on STORE_ID + DATE; IS_OPEN as nullable boolean",
         n0, len(out), f"{int(out['IS_OPEN'].isna().sum()):,} rows without an opening_times record")
    assert len(out) == n0, "opening join changed the row count"
    return out


def add_lifecycle(df: pd.DataFrame, lifecycle: pd.DataFrame, log: list) -> pd.DataFrame:
    n0 = len(df)
    lc = lifecycle.assign(DATE_TO=lifecycle["DATE_TO"].fillna(_FAR_FUTURE))
    if overlap_mask(lc, ["STORE_ID", "ARTICLE_ID"], "DATE_FROM", "DATE_TO").any():
        raise ValueError("lifecycle ranges overlap: resolve before the interval join")
    lk = interval_lookup(df, lc, by=["STORE_ID", "ARTICLE_ID"], date="DATE",
                         start="DATE_FROM", end="DATE_TO", take=["IS_ORDERABLE"])
    pairs = lc[["STORE_ID", "ARTICLE_ID"]].drop_duplicates().assign(HAS_LIFECYCLE=True)
    out = df.assign(IS_LISTED=lk["covered"].to_numpy(), IS_ORDERABLE=_as_bool(lk["IS_ORDERABLE"]).to_numpy())
    out = out.merge(pairs, on=["STORE_ID", "ARTICLE_ID"], how="left", validate="many_to_one")
    out["HAS_LIFECYCLE"] = out["HAS_LIFECYCLE"].eq(True)
    _log(log, "6 + lifecycle", "interval join on STORE_ID + ARTICLE_ID + date in [DATE_FROM, DATE_TO]",
         n0, len(out), f"{(~out['IS_LISTED']).sum():,} rows not listed on their date, of which "
         f"{(~out['HAS_LIFECYCLE']).sum():,} have no lifecycle record for the store/article at all")
    assert len(out) == n0, "lifecycle join changed the row count"
    return out


def add_prices(df: pd.DataFrame, prices: pd.DataFrame, log: list) -> pd.DataFrame:
    n0 = len(df)
    pr = prices.assign(DATE_TO=prices["DATE_TO"].fillna(_FAR_FUTURE))
    if overlap_mask(pr, ["STORE_ID", "ARTICLE_ID"], "DATE_FROM", "DATE_TO").any():
        raise ValueError("price ranges overlap: resolve before the interval join")
    lk = interval_lookup(df, pr, by=["STORE_ID", "ARTICLE_ID"], date="DATE",
                         start="DATE_FROM", end="DATE_TO", take=["PRICE"])
    out = df.assign(REGULAR_PRICE=pd.to_numeric(lk["PRICE"], errors="coerce").to_numpy(dtype="float64"))
    _log(log, "7 + regular prices", "interval join on STORE_ID + ARTICLE_ID + date in [DATE_FROM, DATE_TO]",
         n0, len(out), f"{out['REGULAR_PRICE'].isna().sum():,} rows without a regular price (left as NaN, not imputed)")
    assert len(out) == n0, "price join changed the row count"
    return out


def add_promotions(df: pd.DataFrame, promos: pd.DataFrame, log: list, max_rows: int = 50_000_000) -> pd.DataFrame:
    """Promotions overlap, so they are expanded to days and reduced to ONE price per store/article/day.

    Rule: drop exact duplicate rows, then keep the LOWEST offer price active on a day (the price the
    customer can actually pay). Days with conflicting prices are counted and reported.
    """
    n0 = len(df)
    p = promos.rename(columns={"CONDITION_VALID_FROM": "DATE_FROM", "CONDITION_VALID_TO": "DATE_TO"})
    p = p[["STORE_ID", "ARTICLE_ID", "DATE_FROM", "DATE_TO", "PRICE"]]
    n_all = len(p)
    p = p.drop_duplicates()
    n_dupes = n_all - len(p)
    pairs = df[["STORE_ID", "ARTICLE_ID"]].drop_duplicates()
    p = p.merge(pairs, on=["STORE_ID", "ARTICLE_ID"], how="inner")
    lo, hi = df["DATE"].min(), df["DATE"].max()
    p = p[(p["DATE_TO"].fillna(hi) >= lo) & (p["DATE_FROM"] <= hi)]

    daily = expand_ranges(p, ["STORE_ID", "ARTICLE_ID"], "DATE_FROM", "DATE_TO", lo, hi,
                          extra=["PRICE"], max_rows=max_rows)
    agg = (daily.groupby(KEY, observed=True)["PRICE"]
           .agg(PROMO_PRICE="min", PROMO_PRICE_MAX="max", N_ACTIVE_PROMOS="size").reset_index())
    conflicts = int((agg["PROMO_PRICE_MAX"] != agg["PROMO_PRICE"]).sum())
    multi = int((agg["N_ACTIVE_PROMOS"] > 1).sum())

    out = df.merge(agg, on=KEY, how="left", validate="many_to_one")
    out["N_ACTIVE_PROMOS"] = out["N_ACTIVE_PROMOS"].fillna(0).astype("int16")
    out["IS_PROMO"] = out["PROMO_PRICE"].notna()
    # a promotion that is not cheaper than the regular price is not a discount: the customer is assumed
    # to pay the lower of the two (fmin ignores a missing side). The raw promo price stays in PROMO_PRICE.
    out["IS_PROMO_NOT_CHEAPER"] = out["IS_PROMO"] & out["REGULAR_PRICE"].notna() & (out["PROMO_PRICE"] >= out["REGULAR_PRICE"])
    out["EFFECTIVE_PRICE"] = np.fmin(out["PROMO_PRICE"], out["REGULAR_PRICE"])
    out["DISCOUNT_PCT"] = 1 - out["PROMO_PRICE"] / out["REGULAR_PRICE"]  # <= 0 when not cheaper: kept visible
    n_equal = int((out["IS_PROMO_NOT_CHEAPER"] & (out["PROMO_PRICE"] == out["REGULAR_PRICE"])).sum())
    n_nc = int(out["IS_PROMO_NOT_CHEAPER"].sum())
    _log(log, "8 + promotions",
         "drop exact duplicates; expand to days; keep lowest price per store/article/day; left join",
         n0, len(out),
         f"{n_dupes:,} exact duplicate promo rows dropped; {multi:,} promo store-article-days had >1 active "
         f"promotion, {conflicts:,} of them with different prices (lowest kept); "
         f"{int(out['IS_PROMO'].sum()):,} dataset rows are on promotion; {n_nc:,} of them not cheaper than the "
         f"regular price ({n_equal:,} equal, {n_nc - n_equal:,} higher; EFFECTIVE_PRICE = lower of the two)")
    assert len(out) == n0, "promotion join changed the row count"
    return out


def finalize(df: pd.DataFrame, log: list) -> pd.DataFrame:
    """Add quality flags, downcast dtypes, order columns and rows."""
    n0 = len(df)
    real = ~df["IS_ZERO_FILLED"]
    df = df.assign(
        IS_NONPOSITIVE_QTY=(df["QUANTITY"] <= 0) & real,
        IS_SALE_ON_CLOSED_DAY=real & (df["IS_OPEN"] == False),  # noqa: E712 (nullable boolean)
        # sale outside the listing windows of an article that does have lifecycle records
        IS_UNLISTED_SALE=real & ~df["IS_LISTED"] & df["HAS_LIFECYCLE"],
        # lifecycle status unknown: no record for this store/article, so "unlisted" cannot be concluded
        IS_SALE_WITHOUT_LIFECYCLE=real & ~df["HAS_LIFECYCLE"],
    )
    for c in ["IS_NONPOSITIVE_QTY", "IS_SALE_ON_CLOSED_DAY", "IS_UNLISTED_SALE", "IS_SALE_WITHOUT_LIFECYCLE"]:
        df[c] = df[c].fillna(False).astype(bool)

    for c in ["STORE_ID", "ARTICLE_ID", "KL_ARTICLE_ID", "CATEGORY_ID", "SUBCATEGORY_ID"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], downcast="integer")
    for c in ["QUANTITY", "REGULAR_PRICE", "PROMO_PRICE", "PROMO_PRICE_MAX", "EFFECTIVE_PRICE", "DISCOUNT_PCT"]:
        df[c] = df[c].astype("float32")
    for c in ["UNIT", "ARTICLE_NAME", "CATEGORY_NAME", "SUBCATEGORY_NAME", "SALES_AREA", "OPERATING_AREA"]:
        if c in df:
            df[c] = df[c].astype("category")

    first = ["DATE", "STORE_ID", "ARTICLE_ID", "KL_ARTICLE_ID", "ARTICLE_NAME", "QUANTITY", "UNIT"]
    df = df[first + [c for c in df.columns if c not in first]]
    df = df.sort_values(["STORE_ID", "ARTICLE_ID", "DATE"]).reset_index(drop=True)
    _log(log, "9 flags + dtypes", "quality flags, category/float32/int downcast, sort", n0, len(df))
    return df


def validate(df: pd.DataFrame, raw_sales: pd.DataFrame, log: list) -> pd.DataFrame:
    """Hard checks on the final dataset. Raises AssertionError if a critical check fails."""
    real = ~df["IS_ZERO_FILLED"]
    n_zero = int(df["IS_ZERO_FILLED"].sum())
    expected_rows = int(real.sum()) + n_zero
    checks = [
        ("unique on STORE_ID + ARTICLE_ID + DATE", not df.duplicated(KEY).any()),
        ("no nulls in keys, DATE, QUANTITY, UNIT",
         not df[KEY + ["QUANTITY", "UNIT"]].isna().any().any()),
        ("zero-filled rows have QUANTITY == 0", bool((df.loc[~real, "QUANTITY"] == 0).all())),
        ("quantity conserved (sum of original rows == raw sales)",
         bool(np.isclose(df.loc[real, "QUANTITY"].astype("float64").sum(),
                         raw_sales["QUANTITY"].astype("float64").sum(), rtol=1e-6))),
        ("original rows == raw sales rows (after day aggregation)",
         int(real.sum()) == int(log[0]["rows_after"])),
        ("row count = original + zero-filled", len(df) == expected_rows),
        ("zero-filled rows are open, listed and orderable",
         bool((df.loc[~real, "IS_OPEN"].eq(True) & df.loc[~real, "IS_LISTED"]
               & df.loc[~real, "IS_ORDERABLE"].eq(True)).all())),
        ("one unit per article", df.groupby("ARTICLE_ID", observed=True)["UNIT"].nunique().max() == 1),
        ("promo prices positive", bool((df["PROMO_PRICE"].dropna() > 0).all())),
        ("regular prices positive", bool((df["REGULAR_PRICE"].dropna() > 0).all())),
    ]
    res = pd.DataFrame(checks, columns=["check", "passed"])
    failed = res.loc[~res["passed"], "check"].tolist()
    if failed:
        raise AssertionError(f"validation failed: {failed}")
    return res


# ----------------------------------------------------------------------------- orchestration
def build(tables: dict[str, pd.DataFrame] | None = None, add_zeros: bool = True,
          max_rows: int = 50_000_000, on_duplicates: str = "sum",
          skip_empty_store_days: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run all steps. Returns (dataset, step log, validation results)."""
    t = tables or load_all()
    log: list = []
    df = prepare_sales(t["sales"], t["articles"], log, on_duplicates)
    if add_zeros:
        df = add_zero_rows(df, t["articles"], t["lifecycle"], t["opening_times"], log, max_rows,
                           skip_empty_store_days)
    else:
        df = df.assign(IS_ZERO_FILLED=False)
    df = add_stores(df, t["stores"], log)
    df = add_opening(df, t["opening_times"], log)
    df = add_lifecycle(df, t["lifecycle"], log)
    df = add_prices(df, t["prices"], log)
    df = add_promotions(df, t["promotions"], log, max_rows)
    df = finalize(df, log)
    checks = validate(df, t["sales"], log)
    return df, pd.DataFrame(log), checks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None, help="folder with the 7 raw parquet files")
    ap.add_argument("--out", default="data/processed/consolidated.parquet")
    ap.add_argument("--on-duplicates", choices=["sum", "error"], default="sum",
                    help="duplicate store/article/day sales rows: sum them or stop")
    ap.add_argument("--fill-empty-store-days", action="store_true",
                    help="also create zero rows on open store-days without any sale (default: skip them)")
    ap.add_argument("--no-zeros", action="store_true", help="do not add explicit zero-sales rows")
    a = ap.parse_args()
    df, log, checks = build(load_all(a.data_dir), add_zeros=not a.no_zeros, on_duplicates=a.on_duplicates,
                           skip_empty_store_days=not a.fill_empty_store_days)
    pd.set_option("display.width", 200, "display.max_colwidth", 120)
    print(log.to_string(index=False))
    print(checks.to_string(index=False))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"\nwrote {out}  shape={df.shape}")


if __name__ == "__main__":
    main()
