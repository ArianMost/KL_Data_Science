"""a forecast for a series without its own history (store 2250 opened on 26.02.2025).

The model is trained on the same article in other stores, but on *relative* numbers: every sales-level feature is divided by the
recent level of its own series and the target is the ratio of the sales to that level. The forecast is the predicted ratio
times the level of the new store. The model therefore learns shapes (weekday, promotion uplift, price effect) that carry over
between stores, and not the kilograms of the big stores."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.local_models import make_estimator
from src.local_selection import usable_rows

LEVEL_CHAIN = ("roll_mean_28", "roll_mean_14", "roll_mean_7", "lag_0")        # first one that exists is the level
STORE_SPECIFIC = ("store_code", "article_code", "store_residents", "store_sales_area", "store_operating_area", "store_age")


def is_level_column(c: str) -> bool:
    return c.startswith(("lag_", "roll_mean_", "roll_std_")) or c in ("wkday_mean4", "year_win")


def level(G: pd.DataFrame) -> pd.Series:
    L = pd.Series(np.nan, index=G.index, dtype=float)
    for c in LEVEL_CHAIN:
        L = L.fillna(G[c].astype(float))
    return L.where(L > 0)


def relative_columns(cols: list[str]) -> list[str]:
    return [c for c in cols if c not in STORE_SPECIFIC and c != "target_date"]


def relative_design(G: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    L = level(G)
    X = G[cols].astype(float).copy()
    for c in cols:
        if is_level_column(c):
            X[c] = X[c] / L
    return X, L


def fit_pooled(peers: pd.DataFrame, cols: list[str], start, h: int = 3, seed: int = 0) -> dict:
    """Train on several stores of one article; only target days known at the first origin of the period."""
    cols = relative_columns(cols)
    T = usable_rows(peers, pd.Timestamp(start) - pd.Timedelta(days=h))
    X, L = relative_design(T, cols)
    ok = L.notna()
    if ok.sum() < 200:
        raise ValueError("not enough peer rows")
    ratio = (T.loc[ok, "y"] / L[ok]).clip(lower=0)
    m = make_estimator("hgb", "poisson", seed).fit(X[ok], ratio)
    return {"model": m, "cols": cols, "n_train": int(ok.sum()), "train_end": T.loc[ok, "target_date"].max()}


def predict_pooled(fit: dict, G: pd.DataFrame, start, end, fallback: pd.Series | None = None) -> pd.DataFrame:
    """Forecast = predicted ratio x level. Where the new series has no level yet, `fallback` (a baseline) is used."""
    T = usable_rows(G)[lambda d: (d["target_date"] >= pd.Timestamp(start)) & (d["target_date"] <= pd.Timestamp(end))]
    X, L = relative_design(T, fit["cols"])
    ratio = np.clip(fit["model"].predict(X), 0, None)
    f = pd.Series(ratio * L, index=T.index)
    used_fallback = f.isna()
    if fallback is not None:
        f = f.fillna(fallback.reindex(T.index))
    return pd.DataFrame({"store": T["store"], "article": T["article"], "target_date": T["target_date"], "y": T["y"],
                         "forecast": f, "fallback": used_fallback})