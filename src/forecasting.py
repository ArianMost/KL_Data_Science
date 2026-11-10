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


def make_features(y: pd.Series, h: int, year_lag: bool = True) -> pd.DataFrame:
    """Direct-forecast table for horizon h. Index = origin date t. Uses only y[<= t].

    Columns: lag_k, roll_mean_w, roll_std_w, wkday_mean4 (the same weekday as the target, last 4 weeks),
             year_win (the same weekday a year before the target, +-3 days), target_date, target.
    """
    y = y.astype(float)
    if not isinstance(y.index, pd.DatetimeIndex) or not (np.diff(y.index.values) == np.timedelta64(1, "D")).all():
        raise ValueError("y must be a daily series on a full calendar index (no gaps)")
    X = pd.DataFrame(index=y.index)
    for k in LAGS:
        X[f"lag_{k}"] = y.shift(k)                                   # y[t - k]
    for w in ROLL_WINDOWS:
        r = y.rolling(w, min_periods=w)                               # window y[t-w+1 .. t], ends AT the origin
        X[f"roll_mean_{w}"] = r.mean()
        X[f"roll_std_{w}"] = r.std()
    # same weekday as the target day: y[t + h - 7j], j = 1..4. Needs 7j >= h, so it is already known at t (h <= 7)
    if h > 7:
        raise ValueError("wkday_mean4 is defined for h <= 7")
    X["wkday_mean4"] = pd.concat([y.shift(7 * j - h) for j in range(1, 5)], axis=1).mean(axis=1, skipna=False)
    if year_lag:
        # y[t + h - 364 + i], i in -3..3, all days <= t because h <= 361
        X["year_win"] = pd.concat([y.shift(YEAR_LAG - h - i) for i in range(-YEAR_HALF_WINDOW, YEAR_HALF_WINDOW + 1)], axis=1).mean(axis=1, skipna=False)
    X["target_date"] = y.index + pd.Timedelta(days=h)
    X["target"] = y.shift(-h)                                         # y[t + h]
    return X

def feature_columns(F: pd.DataFrame) -> list[str]:
    return [c for c in F.columns if c not in ("target", "target_date")]


def assert_no_leakage(y: pd.Series, h: int, n_checks: int = 5, seed: int = 0, year_lag: bool = True) -> None:
    """Change every value AFTER the origin and check that the features of that origin do not move."""
    rng = np.random.default_rng(seed)
    base = make_features(y, h, year_lag)
    cols = feature_columns(base)
    valid = base.dropna(subset=cols).index
    for t in rng.choice(valid[:-h - 1], size=min(n_checks, len(valid) - h - 1), replace=False):
        t = pd.Timestamp(t)
        y2 = y.astype(float)          # float copy: the random future values are not integers
        y2[y2.index > t] = rng.uniform(0, 1e6, (y2.index > t).sum())
        f2 = make_features(y2, h, year_lag).loc[t, cols]
        if not np.allclose(base.loc[t, cols].to_numpy(float), f2.to_numpy(float), equal_nan=True):
            raise AssertionError(f"leakage: features at origin {t.date()} change when the future changes (h={h})")

def postprocess(pred, unit: str | None = None, round_pieces: bool = False) -> np.ndarray:
    """Sales cannot be negative. Pieces can optionally be rounded to whole numbers."""
    p = np.clip(np.asarray(pred, dtype=float), 0, None)
    if round_pieces and unit and str(unit).upper().startswith("ST"):
        p = np.round(p)
    return p

def split_by_target(F: pd.DataFrame, test_start: str, test_end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by the TARGET date. Train: targets before test_start. Test: targets inside [test_start, test_end].

    Rows with any missing feature or target are dropped (start of the series, end of the series).
    """
    F = F.dropna(subset=feature_columns(F) + ["target"])
    ts, te = pd.Timestamp(test_start), pd.Timestamp(test_end)
    train = F[F["target_date"] < ts]
    test = F[(F["target_date"] >= ts) & (F["target_date"] <= te)]
    return train, test