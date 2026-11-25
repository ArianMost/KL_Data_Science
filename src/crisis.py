"""Week 5 bonus: the crisis year (01.03.2026 to 28.02.2027) scored with the unchanged Week 4 models.

Steps in this file: combine the two consolidated tables, build the Week 4 features for the series that exist in the
crisis year, score the saved models, and summarise WMAPE and BIAS (pooled, per article, per month).
The original data and the saved models are only read.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import live_forecast as LV
from src import local_features as FE
from src import local_forecasting as LF
from src.crisis_build import STORES, series_mask

KNOWN = ["IS_OPEN", "IS_LISTED", "IS_ORDERABLE", "IS_PROMO", "N_ACTIVE_PROMOS", "DISCOUNT_PCT", "REGULAR_PRICE", "PROMO_PRICE",
         "PROMO_PRICE_MAX", "EFFECTIVE_PRICE", "IS_PROMO_NOT_CHEAPER"]


def combine(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Original and crisis consolidated tables in one table (text ids, so categories of different files do not clash)."""
    parts = []
    for x in (old, new):
        x = x.copy()
        for c in ("STORE_ID", "ARTICLE_NAME"):
            x[c] = x[c].astype(str)
        x["DATE"] = pd.to_datetime(x["DATE"])
        parts.append(x)
    return pd.concat(parts, ignore_index=True, sort=False)


def series_in_both(d: pd.DataFrame, crisis_start) -> list[tuple[str, str]]:
    """(store, article) of the 15 series that have rows both before and in the crisis year."""
    out = []
    for art, stores in STORES.items():
        for s in stores:
            m = (d["STORE_ID"] == str(s)) & (d["ARTICLE_NAME"] == art)
            if m.any() and (d.loc[m, "DATE"] < pd.Timestamp(crisis_start)).any() and (d.loc[m, "DATE"] >= pd.Timestamp(crisis_start)).any():
                out.append((str(s), art))
    return out


def build_features(d: pd.DataFrame, series: list[tuple[str, str]], end, h: int = 3) -> pd.DataFrame:
    """The Week 4 feature table for the given series up to `end`, with the same code as notebook 9."""
    first = d.loc[d["QUANTITY"] > 0].groupby("STORE_ID")["DATE"].min()
    combos = pd.DataFrame([{"store": s, "article": a, "store_first_sale": first[s]} for s, a in series])
    ser = LF.build_all_series(d, combos, end)
    sk = LF.attach_known(d, ser, [c for c in KNOWN if c in d.columns])
    static = LF.store_static(d, {s for s, _ in series})
    return FE.build_all(sk, h, static)


def score_models(feats: pd.DataFrame, part1_dir, start, end) -> pd.DataFrame:
    """Forecast every series on [start, end] with its saved Week 4 model; table in the Week 4 export layout."""
    parts = []
    for (st, art), G in feats.groupby(["store", "article"], sort=True):
        path = LV.model_path(part1_dir, st, art)
        if path is None:
            raise FileNotFoundError(f"no saved model for {st} {art}")
        fit = joblib.load(path)
        parts.append(LV.live_table(fit, LV.is_pooled(path), G, start, end))
    return pd.concat(parts, ignore_index=True)


def _open(t: pd.DataFrame) -> pd.DataFrame:
    return t[t["status"] == "open"]


def pooled(t: pd.DataFrame, col: str = "forecast") -> pd.Series:
    """WMAPE and BIAS of open days, with errors and sales summed first."""
    o = _open(t)
    a, f = o["actual"].to_numpy(float), o[col].to_numpy(float)
    return pd.Series({"WMAPE": np.abs(a - f).sum() / max(a.sum(), 1e-9), "BIAS": (f - a).sum() / max((f + a).sum(), 1e-9), "days": len(o)})


def summary(t: pd.DataFrame, by, col: str = "forecast") -> pd.DataFrame:
    return pd.DataFrame({k: pooled(g, col) for k, g in _open(t).groupby(by)}).T


def monthly(t: pd.DataFrame, col: str = "forecast") -> pd.DataFrame:
    return summary(t.assign(month=t["target_date"].dt.to_period("M")), "month", col)


def reproduces_week4(new: pd.DataFrame, saved: pd.DataFrame, cols: list[str], until=None) -> dict:
    """The rebuilt features must equal the saved Week 4 features on the days both tables have.
    `until`: only compare rows whose target day is on or before this date (the last origin days of the original data had no known target)."""
    a = new.reset_index().rename(columns={new.index.name or "index": "origin"})
    b = saved.reset_index().rename(columns={saved.index.name or "index": "origin"})
    m = a.merge(b, on=["store", "article", "origin"], suffixes=("", "_s"))
    if until is not None:
        m = m[m["target_date"] <= pd.Timestamp(until)]
    cols = [c for c in cols if c in a.columns and c in b.columns and pd.api.types.is_numeric_dtype(a[c])]
    worst, rows = {}, set()
    for c in cols:
        d = np.abs(m[c].to_numpy(float) - m[f"{c}_s"].to_numpy(float))
        d = np.where(np.isnan(d), 0.0, d)               # missing on both sides is equal; one-sided missing is counted below
        one_sided = np.isnan(m[c].to_numpy(float)) != np.isnan(m[f"{c}_s"].to_numpy(float))
        worst[c] = float(d.max()) if len(d) else 0.0
        rows |= set(m.index[(d > 0) | one_sided])
        if one_sided.any():
            worst[c] = max(worst[c], float("inf"))
    col = max(worst, key=worst.get) if worst else None
    bad = m.loc[sorted(rows)]
    return {"rows_compared": len(m), "columns": len(cols), "max_abs_diff": worst[col] if col else 0.0, "worst_column": col,
            "rows_differing": len(rows), "differing_columns": [c for c, v in worst.items() if v > 0],
            "origin_first": bad["origin"].min() if len(bad) else None, "origin_last": bad["origin"].max() if len(bad) else None}


def align_store_codes(F: pd.DataFrame, saved: pd.DataFrame) -> pd.DataFrame:
    """store_code is a factor code over the stores in the table, so it shifts when a store (2250) is left out. It is constant inside a
    local model and has no effect, but take it from the saved Week 4 table so the features are identical."""
    codes = saved.drop_duplicates("store").set_index("store")["store_code"]
    out = F.copy()
    out["store_code"] = out["store"].map(codes).fillna(out["store_code"])
    return out