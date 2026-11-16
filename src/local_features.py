"""features for one store-article series and the horizon T+3.

Row = origin day t (the last day whose sales are known). Target y = sales of day t+h.
Two kinds of columns, and only these two:
  history      computed from sales up to day t (lags, rolling statistics)
  future_known planned information (opening, listing, promotion, price, calendar) read at the TARGET day t+h
Everything is first computed on the date axis with functions that only look backwards, then, for future-known columns, moved by h days.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAGS = (0, 1, 2, 3, 4, 5, 6, 7, 14, 21, 28)
WINDOWS = (7, 14, 28)
STORE_AGE_CAP = 56          # days; beyond this "new store" no longer matters


def _run_length(flag: pd.Series) -> pd.Series:
    """Number of consecutive True values up to and including each day (0 where False). Only looks backwards."""
    f = flag.astype(bool)
    return f.groupby((~f).cumsum()).cumsum().astype(float)


def _days_since(flag: pd.Series) -> pd.Series:
    """Days since the flag was last True (0 on a True day). NaN until the first True. Only looks backwards."""
    idx = pd.Series(np.arange(len(flag), dtype=float), index=flag.index)
    last = idx.where(flag.astype(bool)).ffill()
    return idx - last


def make_local_features(ser: pd.DataFrame, h: int = 3, onehot_weekday: bool = False) -> pd.DataFrame:
    """Feature table of one combination.

    ser: daily, gap-free, indexed by DATE. Needs `sales`, `closed`, `no_row`; the future-known columns IS_PROMO, N_ACTIVE_PROMOS,
         DISCOUNT_PCT, REGULAR_PRICE, PROMO_PRICE, EFFECTIVE_PRICE are used when present.
    Returns one row per origin day t (index `origin_date`) with columns: target `y`, `target_date`, `target_closed`, the features.
    """
    s = ser["sales"].astype(float)
    closed = ser["closed"].astype(bool)
    s_open = s.where(~closed)                           # closed days are missing, not zero: a closure says nothing about demand
    X = pd.DataFrame(index=ser.index)

    # ---- history: sales up to day t
    for k in LAGS:
        X[f"lag_{k}"] = s_open.shift(k)
    for w in WINDOWS:
        r = s_open.rolling(w, min_periods=max(3, w // 2))
        X[f"roll_mean_{w}"] = r.mean()
        X[f"roll_std_{w}"] = r.std()
    # same weekday as the target day, 1 to 4 weeks before it: days t+h-7, t+h-14, ... = shifts 7-h, 14-h, ...
    X["wkday_mean4"] = pd.concat([s_open.shift(7 * k - h) for k in (1, 2, 3, 4)], axis=1).mean(axis=1, skipna=True)
    # around the same date one year earlier (days t+h-364 +- 3): mean of the 7 days ending at t+h-364+3 = t-358
    X["year_win"] = s_open.rolling(7, min_periods=4).mean().shift(364 - h - 3)

    promo = ser["IS_PROMO"].fillna(False).astype(bool) if "IS_PROMO" in ser else pd.Series(False, index=ser.index)
    X["promo_days_last28"] = promo.rolling(28, min_periods=1).sum()                    # up to day t
    X["days_since_promo"] = _days_since(promo)                                         # up to day t

    # ---- future-known, read at the target day t+h  (shift(-h) moves the value of day t+h onto the row of day t)
    fk = pd.DataFrame(index=ser.index)
    fk["target_closed"] = closed.astype(float)
    fk["prev_day_closed"] = closed.shift(1).astype(float)
    fk["days_since_closed"] = _days_since(closed)
    fk["target_not_offered"] = ser["no_row"].astype(float) if "no_row" in ser else 0.0
    fk["is_promo"] = promo.astype(float)
    fk["promo_run_len"] = _run_length(promo)
    fk["promo_start"] = (promo & ~promo.shift(1, fill_value=False)).astype(float)
    fk["n_promos"] = ser["N_ACTIVE_PROMOS"].fillna(0).astype(float) if "N_ACTIVE_PROMOS" in ser else 0.0
    fk["discount_pct"] = ser["DISCOUNT_PCT"].fillna(0).astype(float) if "DISCOUNT_PCT" in ser else 0.0
    price = {c: ser[c].astype(float).ffill() for c in ("REGULAR_PRICE", "EFFECTIVE_PRICE") if c in ser}   # missing price: last known price (backwards fill only)
    if price:
        fk["regular_price"] = price["REGULAR_PRICE"]
        fk["effective_price"] = price["EFFECTIVE_PRICE"]
        fk["price_ratio"] = price["EFFECTIVE_PRICE"] / price["REGULAR_PRICE"]
        fk["price_change_vs_today"] = price["EFFECTIVE_PRICE"] / price["EFFECTIVE_PRICE"].shift(h) - 1     # price on t+h against the price on t
    age = pd.Series(np.arange(len(ser), dtype=float), index=ser.index)                # days since the series (store) started
    fk["store_age"] = age.clip(upper=STORE_AGE_CAP)
    X = X.join(fk.shift(-h))

    # ---- calendar of the target day (computed from the date, so nothing to shift)
    tgt = ser.index + pd.Timedelta(days=h)
    X["weekday"] = tgt.dayofweek.astype(float)
    if onehot_weekday:
        for k in range(1, 7):
            X[f"dow_{k}"] = (tgt.dayofweek == k).astype(float)
    X["day_of_month"] = tgt.day.astype(float)
    doy = tgt.dayofyear.to_numpy()
    X["season_sin"], X["season_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    woy = tgt.isocalendar().week.to_numpy().astype(float)
    X["week_sin"], X["week_cos"] = np.sin(2 * np.pi * woy / 52), np.cos(2 * np.pi * woy / 52)

    X.insert(0, "y", s.shift(-h))
    X.insert(1, "target_date", tgt)
    X = X.iloc[:-h]                                      # the last h origins have no target yet
    X.index.name = "origin_date"
    return X


def feature_columns(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if c not in ("y", "target_date", "store", "article")]


def build_all(sk: pd.DataFrame, h: int = 3, static: pd.DataFrame | None = None, onehot_weekday: bool = False) -> pd.DataFrame:
    """All combinations in one long table. `static` has one row per store (NUM_RESIDENTS, SALES_AREA, OPERATING_AREA).
    store_code and article_code are integer codes for a global model (Bonus); in a local model they are constant and drop out."""
    parts = []
    for (st, art), g in sk.groupby(["store", "article"], sort=True):
        X = make_local_features(g, h, onehot_weekday)
        X.insert(0, "article", art)
        X.insert(0, "store", st)
        parts.append(X)
    out = pd.concat(parts)
    out["store_code"] = pd.factorize(out["store"], sort=True)[0].astype(float)
    out["article_code"] = pd.factorize(out["article"], sort=True)[0].astype(float)
    if static is not None:
        st = static.copy()
        st.index = st.index.astype(str)
        for src, dst in (("NUM_RESIDENTS", "store_residents"), ("SALES_AREA", "store_sales_area"), ("OPERATING_AREA", "store_operating_area")):
            if src in st:
                out[dst] = out["store"].map(pd.to_numeric(st[src], errors="coerce"))
    return out