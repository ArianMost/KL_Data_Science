from __future__ import annotations
import pandas as pd

HORIZON = 3
MANDATORY_STORES = (2350, 2250, 2850, 1000, 1900)


def _store_day_sales(d: pd.DataFrame, article: str, start=None, end=None, open_only: bool = True) -> pd.Series:
    """Sales per store and day of one article. Returns and non-positive rows are left out; closed days are left out by default."""
    a = d[(d["ARTICLE_NAME"].astype(str) == article) & ~d["IS_NONPOSITIVE_QTY"]]
    if open_only:
        a = a[a["IS_OPEN"].fillna(False).astype(bool)]
    if start is not None:
        a = a[a["DATE"] >= pd.Timestamp(start)]
    if end is not None:
        a = a[a["DATE"] <= pd.Timestamp(end)]
    return a.groupby(["STORE_ID", "DATE"])["QUANTITY"].sum()


def rank_stores(d: pd.DataFrame, article: str, end, start=None) -> pd.DataFrame:
    """One row per store: volume and how regularly the article sells, from the TRAINING period only (never the test year).

    total            sum of sales on open days
    share_days_sold  share of open days with sales above 0
    months_active    number of calendar months with any sales
    """
    s = _store_day_sales(d, article, start, end)
    g = s.groupby(level="STORE_ID")
    out = pd.DataFrame({"total": g.sum(), "open_days": g.size(), "share_days_sold": g.apply(lambda x: float((x > 0).mean()))})
    months = s.reset_index().assign(month=lambda x: x["DATE"].dt.to_period("M")).groupby(["STORE_ID", "month"])["QUANTITY"].sum()
    out["months_active"] = (months > 0).groupby(level="STORE_ID").sum()
    return out.sort_values("total", ascending=False)


def pick_stores(rank: pd.DataFrame, n: int = 5, min_share_days: float = 0.3, min_months: int = 8, exclude=()) -> list:
    """Top n stores by volume among the stores that sell the article regularly enough to be forecastable."""
    ok = rank[(rank["share_days_sold"] >= min_share_days) & (rank["months_active"] >= min_months)]
    ok = ok[~ok.index.astype(str).isin([str(e) for e in exclude])]
    return list(ok.index[:n])


def combination_check(d: pd.DataFrame, stores, articles, start, end) -> pd.DataFrame:
    """For every store-article combination: is it present, and how much of the period has sales? One row per combination."""
    rows = []
    sid = d["STORE_ID"].astype(str)
    for art in articles:
        for st in stores:
            a = d[(sid == str(st)) & (d["ARTICLE_NAME"].astype(str) == art)]
            s = _store_day_sales(a, art, start, end) if len(a) else pd.Series(dtype=float)
            first = a.loc[a["QUANTITY"] > 0, "DATE"].min() if len(a) else pd.NaT
            store_first = d.loc[(sid == str(st)) & (d["QUANTITY"] > 0), "DATE"].min()
            rows.append({"store": st, "article": art, "found": len(a) > 0, "open_days": len(s),
                         "share_days_sold": float((s > 0).mean()) if len(s) else float("nan"),
                         "first_sale": first, "store_first_sale": store_first,
                         "last_sale": a.loc[a["QUANTITY"] > 0, "DATE"].max() if len(a) else pd.NaT,
                         # days of own history before the period starts: what a local model can learn from
                         "history_days": max(0, (pd.Timestamp(start) - first).days) if pd.notna(first) else 0})
    return pd.DataFrame(rows)