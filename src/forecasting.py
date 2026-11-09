"""Week 3, Part 1: daily article series and a leak-free feature table for direct T+h forecasting.

Vocabulary used everywhere:
  origin t   the day we forecast FROM. Everything known up to and including day t may be used.
  horizon h  how many days ahead we forecast (2 or 7).
  target     the aggregated sales on day t + h.
A feature row belongs to its origin t. Its target date is t + h.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAGS = (0, 1, 2, 3, 4, 5, 6, 7, 13, 14, 21, 28)      # days back from the origin
ROLL_WINDOWS = (7, 14, 28)                             # windows that END at the origin
YEAR_LAG = 364                                         # same weekday one year before the target day
YEAR_HALF_WINDOW = 3                                   # +- days around that day, averaged


def find_article(d: pd.DataFrame, pattern: str, exact: str | None = None) -> str:
    """Return the one ARTICLE_NAME that contains `pattern` (case-insensitive). Several or none: raise with the candidates."""
    names = d["ARTICLE_NAME"].astype(str).drop_duplicates().sort_values()
    if exact is not None:
        if exact not in set(names):
            raise ValueError(f"'{exact}' is not an article name. Similar: {list(names[names.str.contains(pattern, case=False, regex=False)])}")
        return exact
    hits = names[names.str.contains(pattern, case=False, regex=False)]
    if len(hits) != 1:
        raise ValueError(f"pattern '{pattern}' matches {len(hits)} articles: {list(hits)}. Pass the exact name.")
    return hits.iloc[0]


def chain_closed_days(d: pd.DataFrame) -> pd.Series:
    """True on calendar days where no store was open at all (holidays). Index: every day from first to last date."""
    cal = pd.date_range(d["DATE"].min(), d["DATE"].max(), freq="D")
    n_open = d[d["IS_OPEN"]].groupby("DATE")["STORE_ID"].nunique().reindex(cal).fillna(0)
    return (n_open == 0).rename("chain_closed")

def daily_series(d: pd.DataFrame, article: str, calendar: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """One row per calendar day: total sales over all stores, and how many stores sold the article that day.

    Days without any row become 0 (no sales), so the series has no gaps and lags are real calendar lags.
    Rows with a non-positive quantity (returns, corrections) are left out of the sum.
    """
    a = d[(d["ARTICLE_NAME"].astype(str) == article) & ~d["IS_NONPOSITIVE_QTY"]]
    cal = calendar if calendar is not None else pd.date_range(d["DATE"].min(), d["DATE"].max(), freq="D")
    g = (a.assign(_pos=a["QUANTITY"] > 0).groupby("DATE").agg(sales=("QUANTITY", "sum"), n_stores_selling=("_pos", "sum")))
    out = g.reindex(cal)
    out["sales"] = out["sales"].fillna(0.0)
    out["n_stores_selling"] = out["n_stores_selling"].fillna(0).astype(int)
    out.index.name = "DATE"
    return out