"""Bonus step 0: compare the five new raw tables with the original ones. Prints coarse 'Finding:' lines, no raw values.

    python -m src.crisis_check --orig data/raw --new data/crisis/raw

The new folder has lifecycle, opening_times, prices, promotions and sales. articles and stores are read
from the original folder (they are not in the new one), so it also checks the new ids exist there.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

NEW_TABLES = ["lifecycle", "opening_times", "prices", "promotions", "sales"]
DATE_COLS = {"lifecycle": ["DATE_FROM", "DATE_TO"], "opening_times": ["DATE"], "prices": ["DATE_FROM", "DATE_TO"],
             "promotions": ["CONDITION_VALID_FROM", "CONDITION_VALID_TO"], "sales": ["BON_DATE"]}
STORES = (2350, 2250, 2850, 1000, 1900, 1350, 1550, 1800, 3000, 3050)
SERIES = [("Bananen kg", s) for s in (2350, 2250, 2850, 1000, 1900)] + [("Orangen kg", s) for s in (2350, 2250, 2850, 1000, 1900)] \
    + [("Wassermelonen kg", s) for s in (1350, 1550, 1800, 3000, 3050)]


def read(folder: Path, name: str) -> pd.DataFrame:
    df = pd.read_parquet(folder / f"{name}.parquet")
    df.columns = [str(c).strip() for c in df.columns]
    return df.rename(columns={"UNIT_ID": "UNIT"})


def date_range(df: pd.DataFrame, cols: list[str]) -> str:
    out = []
    for c in cols:
        if c in df.columns:
            v = pd.to_datetime(df[c], errors="coerce")
            v = v[v.dt.year < 2262]
            out.append(f"{c} {v.min():%Y-%m-%d} to {v.max():%Y-%m-%d}")
    return "; ".join(out)


def finding(text: str) -> None:
    print("Finding:", text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--orig", default="data/raw")
    ap.add_argument("--new", default="data/crisis/raw")
    a = ap.parse_args()
    orig, new = Path(a.orig), Path(a.new)

    # 1. schema per table
    tabs = {}
    for t in NEW_TABLES:
        o, n = read(orig, t), read(new, t)
        tabs[t] = (o, n)
        same = list(o.columns) == list(n.columns)
        diff = "" if same else f" only in original: {sorted(set(o.columns) - set(n.columns))}; only in new: {sorted(set(n.columns) - set(o.columns))}"
        dtype_diff = [c for c in o.columns if c in n.columns and str(o[c].dtype) != str(n[c].dtype)]
        finding(f"{t}: columns {'identical' if same else 'DIFFER'}{diff}; dtype differences: {dtype_diff or 'none'}; "
                f"rows original {len(o):,} vs new {len(n):,}")
        finding(f"{t}: dates original [{date_range(o, DATE_COLS[t])}] | new [{date_range(n, DATE_COLS[t])}]")

    # 2. ids
    o_s, n_s = tabs["sales"]
    articles, stores = read(orig, "articles"), read(orig, "stores")
    os_, ns_ = set(o_s["STORE_ID"].astype(str)), set(n_s["STORE_ID"].astype(str))
    oa, na = set(o_s["KL_ARTICLE_ID"].astype(str)), set(n_s["KL_ARTICLE_ID"].astype(str))
    finding(f"sales stores: original {len(os_)}, new {len(ns_)}, shared {len(os_ & ns_)}, only new {len(ns_ - os_)}; "
            f"articles: original {len(oa)}, new {len(na)}, shared {len(oa & na)}, only new {len(na - oa)}")
    known_a = set(articles["KL_ARTICLE_ID"].astype(str)); known_s = set(stores["STORE_ID"].astype(str))
    finding(f"new sales ids missing from the original articles table: {len(na - known_a)} of {len(na)}; "
            f"from the stores table: {len(ns_ - known_s)} of {len(ns_)}")

    # 3. overlap of store-article-days
    key = ["STORE_ID", "KL_ARTICLE_ID", "BON_DATE"]
    def keys(df):
        k = df[key].copy(); k["BON_DATE"] = pd.to_datetime(k["BON_DATE"]).dt.normalize()
        return k.astype({"STORE_ID": str, "KL_ARTICLE_ID": str}).drop_duplicates()
    ko, kn = keys(o_s), keys(n_s)
    both = ko.merge(kn, on=key)
    finding(f"store-article-days: original {len(ko):,}, new {len(kn):,}, in both {len(both):,} "
            f"({len(both) / max(len(kn), 1):.0%} of new, {len(both) / max(len(ko), 1):.0%} of original)")
    finding(f"duplicate store-article-day rows: original {len(o_s) - len(ko):,}, new {len(n_s) - len(kn):,}")

    # 4. the 15 series
    name = pd.concat([o_s, n_s]).drop_duplicates("KL_ARTICLE_ID").assign(k=lambda x: x["KL_ARTICLE_ID"].astype(str)).set_index("k")["ARTICLE_NAME"].astype(str)
    def with_names(df):
        d = df.assign(STORE_ID=df["STORE_ID"].astype(str), A=df["KL_ARTICLE_ID"].astype(str).map(name))
        return d
    on_, nn_ = with_names(o_s), with_names(n_s)
    have_o = {(a_, int(s)) for a_, s in on_[["A", "STORE_ID"]].drop_duplicates().itertuples(index=False)}
    have_n = {(a_, int(s)) for a_, s in nn_[["A", "STORE_ID"]].drop_duplicates().itertuples(index=False)}
    finding(f"the 15 series: {sum(s in have_o for s in SERIES)} in the original sales, {sum(s in have_n for s in SERIES)} in the new sales; "
            f"missing in new: {[s for s in SERIES if s not in have_n] or 'none'}")

    # 5. level on the shared days, per article (coarse): is the crisis already visible in sales?
    m = on_.assign(BON_DATE=pd.to_datetime(on_["BON_DATE"]).dt.normalize()).groupby(["A", "STORE_ID", "BON_DATE"])["QUANTITY"].sum().rename("old")
    n = nn_.assign(BON_DATE=pd.to_datetime(nn_["BON_DATE"]).dt.normalize()).groupby(["A", "STORE_ID", "BON_DATE"])["QUANTITY"].sum().rename("new")
    j = pd.concat([m, n], axis=1, join="inner").reset_index()
    j = j[j["A"].isin({s[0] for s in SERIES})]
    if len(j):
        for art, g in j.groupby("A"):
            finding(f"{art}: on {len(g):,} shared store-days the new sales are {g['new'].sum() / max(g['old'].sum(), 1e-9):.2f} x the original "
                    f"(share of days with identical value {(g['new'] == g['old']).mean():.0%})")
    else:
        finding("no shared store-days for the three articles: the new data does not overlap the original on the series")


if __name__ == "__main__":
    main()