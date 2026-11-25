"""Bonus step 1: build the consolidated dataset of the new (crisis) year with the Week 1 pipeline.

    python -m src.crisis_build --orig data/raw --new data/crisis/raw \
        --out data/crisis/processed/consolidated.parquet --old-consolidated data/processed/consolidated.parquet

lifecycle, opening_times, prices, promotions and sales come from --new; articles and stores from --orig
(the new folder has no such tables). The original consolidated file is only read, never written.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src import build_dataset as B
from src import load as L

NEW_TABLES = ["lifecycle", "opening_times", "prices", "promotions", "sales"]
STORES = {"Bananen kg": (2350, 2250, 2850, 1000, 1900), "Orangen kg": (2350, 2250, 2850, 1000, 1900),
          "Wassermelonen kg": (1350, 1550, 1800, 3000, 3050)}


def finding(t: str) -> None:
    print("Finding:", t)


def series_mask(d: pd.DataFrame) -> pd.Series:
    """Rows of the 15 store-article series."""
    ok = pd.Series(False, index=d.index)
    sid = d["STORE_ID"].astype(str)
    for art, stores in STORES.items():
        ok |= (d["ARTICLE_NAME"].astype(str) == art) & sid.isin([str(s) for s in stores])
    return ok


def level(d: pd.DataFrame) -> pd.DataFrame:
    """Per article and calendar month: mean sales per open store-day, promo share, over the 15 series."""
    x = d[series_mask(d) & d["IS_OPEN"].fillna(False).astype(bool) & ~d["IS_NONPOSITIVE_QTY"].astype(bool)]
    x = x.assign(M=x["DATE"].dt.month)
    return x.groupby([x["ARTICLE_NAME"].astype(str), "M"], observed=True).agg(mean_qty=("QUANTITY", "mean"), promo=("IS_PROMO", "mean"), rows=("QUANTITY", "size"))


def _d(x, nd=2):
    return {int(k): round(float(v), nd) if nd else int(v) for k, v in x.items()}


def report(new: pd.DataFrame, old: pd.DataFrame) -> None:
    finding(f"new consolidated: {len(new):,} rows, {new['STORE_ID'].nunique()} stores, {new['ARTICLE_NAME'].nunique()} articles, "
            f"{new['DATE'].min():%Y-%m-%d} to {new['DATE'].max():%Y-%m-%d}")
    m = series_mask(new)
    have = new[m].groupby([new.loc[m, "ARTICLE_NAME"].astype(str), new.loc[m, "STORE_ID"].astype(str)]).size()
    names = sorted(new["ARTICLE_NAME"].astype(str).unique())
    if not any(k in names for k in STORES):
        finding(f"none of the expected article names found; names starting with B, O or W: {[n for n in names if n[:1] in 'BOW']}")
    finding(f"series present in the new year: {len(have)} of 15; open days per series min {int(have.min()) if len(have) else 0}, "
            f"max {int(have.max()) if len(have) else 0}")
    absent = [(a, s) for a, ss in STORES.items() for s in ss if (a, str(s)) not in have.index]
    finding(f"series missing: {absent or 'none'}")
    first = new[m].groupby([new.loc[m, "ARTICLE_NAME"].astype(str), new.loc[m, "STORE_ID"].astype(str)])["DATE"].min()
    finding(f"series whose first day is later than 2026-03-08: {[(a, s) for (a, s), v in first.items() if v > pd.Timestamp('2026-03-08')] or 'none'}")
    # same calendar days one year earlier = the last year of the original data
    ref = old[(old["DATE"] >= new["DATE"].min() - pd.DateOffset(years=1)) & (old["DATE"] <= new["DATE"].max() - pd.DateOffset(years=1))]
    ln, lo = level(new), level(ref)
    for art in STORES:
        if art not in ln.index.get_level_values(0) or art not in lo.index.get_level_values(0):
            finding(f"{art}: not in both years"); continue
        r = (ln.loc[art, "mean_qty"] / lo.loc[art, "mean_qty"]).round(2)
        p = (ln.loc[art, "promo"] - lo.loc[art, "promo"]).mul(100).round(0)
        finding(f"{art}: mean sales per open store-day, new / year earlier, by month {_d(r)}; promo share change in points {_d(p, 0)}")
    finding(f"open-day share on the 15 series: new {new.loc[m, 'IS_OPEN'].fillna(False).astype(bool).mean():.2f}, "
            f"year earlier {ref.loc[series_mask(ref), 'IS_OPEN'].fillna(False).astype(bool).mean():.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--orig", default="data/raw")
    ap.add_argument("--new", default="data/crisis/raw")
    ap.add_argument("--out", default="data/crisis/processed/consolidated.parquet")
    ap.add_argument("--old-consolidated", default="data/processed/consolidated.parquet")
    ap.add_argument("--report-only", action="store_true", help="skip the build, report on the existing --out file")
    a = ap.parse_args()
    out = Path(a.out)
    if out.resolve() == Path(a.old_consolidated).resolve():
        raise SystemExit("--out must not be the original consolidated file")
    if a.report_only:
        df = pd.read_parquet(out)
    else:
        t = {n: L.load_table(n, a.orig) for n in ["articles", "stores"]}
        t.update({n: L.load_table(n, a.new) for n in NEW_TABLES})
        df, log, checks = B.build(t)
        pd.set_option("display.width", 200, "display.max_colwidth", 100)
        print(log.to_string(index=False)); print(checks.to_string(index=False))
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, index=False)
        print(f"\nwrote {out} shape={df.shape}\n")
    df["DATE"] = pd.to_datetime(df["DATE"])
    old = pd.read_parquet(a.old_consolidated)
    old["DATE"] = pd.to_datetime(old["DATE"])
    report(df, old)


if __name__ == "__main__":
    main()