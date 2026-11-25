"""Week 4: helpers for the store-article level (local models, horizon T+3).

Step 1 (this file so far): choose the 15 store-article combinations and check that they have enough sales.
"""
from __future__ import annotations

import pandas as pd

MANDATORY_STORES = (2350, 2250, 2850, 1000, 1900)
HORIZON = 3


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


def build_series(d: pd.DataFrame, store, article: str, start, end, store_days=None) -> pd.DataFrame:
    """Gap-free daily series of one store and one article from `start` (first day the store sold anything) to `end`.

    sales    sum of positive quantities of the day; days without any row count as 0
    closed   the store has NO row at all that day (any article), or IS_OPEN is False. In this dataset a closure (holiday) shows up
             as a missing day, not as a row with IS_OPEN = False. We keep the day with 0 sales and flag it, so a lag of 7 rows is 7 days
    no_row   the store was present but this article has no row (not listed or not offered that day); filled with 0 sales
    """
    sid = d["STORE_ID"].astype(str) == str(store)
    a = d[sid & (d["ARTICLE_NAME"].astype(str) == article)]
    cal = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="D", name="DATE")
    if store_days is None:
        store_days = pd.DatetimeIndex(d.loc[sid, "DATE"].unique())
    sales = a[~a["IS_NONPOSITIVE_QTY"]].groupby("DATE")["QUANTITY"].sum().reindex(cal)
    has_row = a.groupby("DATE").size().reindex(cal).fillna(0) > 0
    is_open = a.groupby("DATE")["IS_OPEN"].agg(lambda x: x.astype("boolean").all()).reindex(cal)
    closed = ~cal.isin(store_days) | (is_open == False).fillna(False)  # noqa: E712  (a missing flag, i.e. no row for this article, is not a closure)
    out = pd.DataFrame({"sales": sales.fillna(0.0), "closed": closed.to_numpy(dtype=bool),
                        "no_row": (~has_row & ~closed).to_numpy(dtype=bool)}, index=cal)
    out.insert(0, "article", article)
    out.insert(0, "store", str(store))
    return out


def build_all_series(d: pd.DataFrame, combos: pd.DataFrame, end) -> pd.DataFrame:
    """All combinations in one long table. Each series starts on the first day its STORE sold anything (before that the store did not exist,
    which is not the same as zero demand)."""
    stores = {str(s) for s in combos["store"]}
    sd = d.loc[d["STORE_ID"].astype(str).isin(stores), ["STORE_ID", "DATE"]].drop_duplicates()
    sd["STORE_ID"] = sd["STORE_ID"].astype(str)
    days = {k: pd.DatetimeIndex(v["DATE"]) for k, v in sd.groupby("STORE_ID")}
    parts = [build_series(d, r.store, r.article, r.store_first_sale, end, days.get(str(r.store), pd.DatetimeIndex([]))) for r in combos.itertuples()]
    return pd.concat(parts)


# ----------------------------------------------------------------------------- Step 4: what is known three days ahead
# Every column of the consolidated dataset gets exactly one rule. The rule decides how a feature may use it.
#   future_known  planned or calendar information: the value of the TARGET day t+3 may be used (opening, listing, promotion, price, calendar)
#   static        does not change over time (store size, article group, keys): usable as is
#   sales_derived computed from what was sold: forbidden as a feature on or after the origin day, because it reveals the sale itself.
#                 Only past sales (lags up to day t) are allowed
#   key           identifies the row
FUTURE_KNOWN = {
    "IS_OPEN": "opening times are fixed in advance", "OPEN_FROM": "opening hours are fixed in advance", "OPEN_TO": "opening hours are fixed in advance",
    "IS_LISTED": "listing windows come from the lifecycle table (planned)", "IS_ORDERABLE": "lifecycle table (planned)",
    "IS_PROMO": "promotions are planned in advance", "N_ACTIVE_PROMOS": "promotions are planned in advance",
    "DISCOUNT_PCT": "promotion price is part of the plan", "PROMO_PRICE": "promotion price is part of the plan",
    "PROMO_PRICE_MAX": "promotion price is part of the plan", "IS_PROMO_NOT_CHEAPER": "promotion price is part of the plan",
    "REGULAR_PRICE": "regular prices are set in advance", "EFFECTIVE_PRICE": "price valid on the day (regular or promotion)",
    "MONTH": "calendar", "WEEKDAY": "calendar", "YEAR": "calendar",
}
STATIC = {
    "NUM_RESIDENTS": "store attribute", "SALES_AREA": "store attribute", "OPERATING_AREA": "store attribute",
    "CATEGORY_ID": "article group", "CATEGORY_NAME": "article group", "SUBCATEGORY_ID": "article group", "SUBCATEGORY_NAME": "article group",
    "UNIT": "article attribute", "HAS_LIFECYCLE": "article attribute", "KL_ARTICLE_ID": "article key", "ARTICLE_ID": "article key",
    "ARTICLE_NAME": "article key", "STORE_ID": "store key",
}
SALES_DERIVED = {
    "QUANTITY": "the target itself", "IS_ZERO_FILLED": "True exactly when there was no sale that day", "IS_NONPOSITIVE_QTY": "computed from the quantity",
    "IS_SALE_ON_CLOSED_DAY": "needs a sale to exist", "IS_UNLISTED_SALE": "needs a sale to exist", "IS_SALE_WITHOUT_LIFECYCLE": "needs a sale to exist",
}
KEYS = {"DATE": "date of the row"}


def column_rules(columns) -> pd.DataFrame:
    """One rule per column. A column that has no rule is marked UNCLASSIFIED, so a new column can never slip into the features unnoticed."""
    rows = []
    for c in columns:
        for rule, table in (("future_known", FUTURE_KNOWN), ("static", STATIC), ("sales_derived", SALES_DERIVED), ("key", KEYS)):
            if c in table:
                rows.append({"column": c, "rule": rule, "reason": table[c]})
                break
        else:
            rows.append({"column": c, "rule": "UNCLASSIFIED", "reason": "decide before use"})
    return pd.DataFrame(rows)


def attach_known(d: pd.DataFrame, series: pd.DataFrame, cols) -> pd.DataFrame:
    """Add future-known columns to the daily series (join on store, article and date). Days without a row, i.e. closed days, get NaN."""
    bad = [c for c in cols if c not in FUTURE_KNOWN]
    if bad:
        raise ValueError(f"not future-known columns: {bad}")
    stores = {str(s) for s in series["store"].unique()}
    arts = set(series["article"].unique())
    x = d.loc[d["STORE_ID"].astype(str).isin(stores) & d["ARTICLE_NAME"].astype(str).isin(arts), ["STORE_ID", "ARTICLE_NAME", "DATE"] + list(cols)].copy()
    x["store"], x["article"] = x["STORE_ID"].astype(str), x["ARTICLE_NAME"].astype(str)
    x = x.drop(columns=["STORE_ID", "ARTICLE_NAME"])
    if x.duplicated(["store", "article", "DATE"]).any():
        raise ValueError("more than one row per store, article and date")
    s = series.reset_index()
    out = s.merge(x, on=["store", "article", "DATE"], how="left").set_index("DATE")
    out.index.name = "DATE"
    return out


def store_static(d: pd.DataFrame, stores) -> pd.DataFrame:
    """One row per store with the static attributes (first value; they do not change over time)."""
    cols = [c for c in ("NUM_RESIDENTS", "SALES_AREA", "OPERATING_AREA") if c in d.columns]
    x = d.loc[d["STORE_ID"].astype(str).isin({str(s) for s in stores}), ["STORE_ID"] + cols].copy()
    x["STORE_ID"] = x["STORE_ID"].astype(str)
    return x.groupby("STORE_ID").first()