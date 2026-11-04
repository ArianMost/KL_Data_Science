"""Week 2, Part 1: behaviour features per article and per store, plus scaling.

Design rule: every feature is *scale-free* (a ratio, a share, or a log ratio), so that clusters describe how
demand BEHAVES, not how large it is, and kg and pieces never meet in one number. Size is kept in the profile
columns (MEAN_DAILY_QTY, SIZE_INDEX ...) for reading the clusters, not for forming them.

Input is the demand frame from `plots.demand_frame` (open, listed, orderable days; zero rows included).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# features that may go into a clustering (the notebook chooses which to use)
ARTICLE_FEATURES = ["SEAS_STRENGTH", "SEAS_COS", "SEAS_SIN", "WEEKDAY_AMP", "NOISE", "TREND",
                    "ZERO_SHARE", "PROMO_SHARE", "PROMO_UPLIFT"]
STORE_FEATURES = ["SIZE_INDEX", "SEAS_STRENGTH", "SEAS_COS", "SEAS_SIN", "WEEKDAY_AMP", "NOISE", "TREND",
                  "ZERO_SHARE", "PROMO_SHARE", "PROMO_UPLIFT"]
FEATURE_HELP = {
    "SEAS_STRENGTH": "how much demand varies between months (std of the monthly index; 0 = flat)",
    "SEAS_COS": "season phase, cosine of the peak month (first yearly harmonic, with strength)",
    "SEAS_SIN": "season phase, sine of the peak month (first yearly harmonic, with strength)",
    "WEEKDAY_AMP": "how much demand varies between weekdays (std of the weekday index)",
    "NOISE": "day-to-day noise around the 4-week running median, after removing the weekday pattern",
    "TREND": "yearly relative change after removing the seasonal pattern",
    "ZERO_SHARE": "share of open, listed days with zero recorded sales (intermittency)",
    "PROMO_SHARE": "share of days on a real promotion",
    "PROMO_UPLIFT": "log of demand on promotion days vs the same store-article's non-promotion days of the same month",
    "SIZE_INDEX": "log of average relative sales; 0 = chain average (store level only)",
}


# ----------------------------------------------------------------------------- time-series features
def ts_features(s: pd.Series) -> dict:
    """Seasonality, weekday, noise and trend of one daily demand series (index = DATE)."""
    s = s.dropna().astype(float).sort_index()
    out = dict.fromkeys(["SEAS_STRENGTH", "SEAS_COS", "SEAS_SIN", "WEEKDAY_AMP", "NOISE", "TREND"], np.nan)
    if len(s) < 60 or s.mean() <= 0:
        return out
    s = s / s.mean()
    # --- season: monthly index and its first yearly harmonic
    mm = s.groupby(s.index.month).mean().reindex(range(1, 13))
    if mm.notna().sum() >= 6:
        idx = (mm / mm.mean()).fillna(1.0).to_numpy()
        theta = 2 * np.pi * (np.arange(12)) / 12
        out["SEAS_STRENGTH"] = float(idx.std())
        out["SEAS_COS"] = float(2 * (idx * np.cos(theta)).mean())
        out["SEAS_SIN"] = float(2 * (idx * np.sin(theta)).mean())
    # --- weekday
    wd = s.groupby(s.index.dayofweek).mean()
    if len(wd) == 7 and wd.mean() > 0:
        out["WEEKDAY_AMP"] = float((wd / wd.mean()).std())
    # --- noise around a 4-week running median, AFTER removing the weekday pattern (so it does not repeat WEEKDAY_AMP)
    wdi = (wd / wd.mean()) if len(wd) == 7 and wd.mean() > 0 else pd.Series(1.0, index=range(7))
    wdi = wdi.where(wdi > 0, 1.0)
    d = (s / wdi.reindex(s.index.dayofweek).to_numpy()).asfreq("D")
    rm = d.rolling(29, center=True, min_periods=15).median()
    r = ((d - rm) / rm).where(rm > 0).replace([np.inf, -np.inf], np.nan).clip(-1, 5).dropna()
    if len(r) > 30:
        out["NOISE"] = float(r.std())
    # --- trend: monthly means without the month-of-year pattern, slope per year relative to the mean
    m = s.resample("MS").mean().iloc[1:-1]            # drop the first and last (partial) month
    if len(m) >= 24:
        moy = m.groupby(m.index.month).transform("mean")
        ratio = (m / moy).where(moy > 0).dropna()
        if len(ratio) >= 24 and ratio.mean() > 0:
            t = (ratio.index.year + (ratio.index.month - 1) / 12).to_numpy()
            out["TREND"] = float(np.polyfit(t, ratio.to_numpy(), 1)[0] / ratio.mean())
    return out


def promo_features(x: pd.DataFrame, by: str) -> pd.DataFrame:
    """PROMO_SHARE and PROMO_UPLIFT per `by` (ARTICLE_ID or STORE_ID).

    Uplift = log(demand on a promotion day / mean demand of the SAME store-article in the SAME month without
    promotion), averaged. The same-month baseline keeps the season out of the uplift: seasonal articles are
    promoted in season, and a whole-year baseline would turn the season into 'promotion response'.
    Groups without any comparable promotion get uplift 0 (no evidence, treated as neutral).
    """
    promo = x["IS_PROMO"] & ~x["IS_PROMO_NOT_CHEAPER"]
    key = ["STORE_ID", "ARTICLE_ID"]
    t = x[key + ["DATE", "QUANTITY"]].assign(PROMO=promo.to_numpy())
    t["YM"] = t["DATE"].dt.year * 100 + t["DATE"].dt.month
    base = t[~t["PROMO"]].groupby(key + ["YM"], observed=True)["QUANTITY"].mean().rename("BASE")
    p = t[t["PROMO"]].join(base, on=key + ["YM"])
    p = p[p["BASE"] > 0]
    p["RATIO"] = p["QUANTITY"] / p["BASE"]
    per = p.groupby(key, observed=True)["RATIO"].mean().reset_index()
    per["LOGR"] = np.log(per["RATIO"].clip(lower=1e-3))
    uplift = per.groupby(by, observed=True)["LOGR"].mean().rename("PROMO_UPLIFT")
    share = t.groupby(x[by].to_numpy(), observed=True)["PROMO"].mean().rename("PROMO_SHARE")
    out = pd.concat([share, uplift], axis=1)
    out["PROMO_UPLIFT"] = out["PROMO_UPLIFT"].fillna(0.0)
    out.index.name = by
    return out


# ----------------------------------------------------------------------------- aggregation levels
def article_features(x: pd.DataFrame) -> pd.DataFrame:
    """Level 1: one row per article. Series = average quantity per store-article-day."""
    rows = {}
    for art, g in x.groupby("ARTICLE_ID", observed=True):
        rows[art] = ts_features(g.groupby("DATE")["QUANTITY"].mean())
    F = pd.DataFrame.from_dict(rows, orient="index")
    F.index.name = "ARTICLE_ID"
    F["ZERO_SHARE"] = x.groupby("ARTICLE_ID", observed=True)["IS_ZERO_FILLED"].mean()
    F = F.join(promo_features(x, "ARTICLE_ID"))
    prof = (x.groupby("ARTICLE_ID", observed=True)
            .agg(ARTICLE_NAME=("ARTICLE_NAME", "first"), UNIT=("UNIT", "first"),
                 MEAN_DAILY_QTY=("QUANTITY", "mean"), N_STORES=("STORE_ID", "nunique")))
    prof["ARTICLE_NAME"] = prof["ARTICLE_NAME"].astype(str)
    prof["UNIT"] = prof["UNIT"].astype(str)
    return prof.join(F).reset_index()


def store_features(x: pd.DataFrame, d: pd.DataFrame | None = None) -> pd.DataFrame:
    """Level 2: one row per store. Demand is made unit-free first: each row is divided by its article's mean,
    so one store-day is 'how much more or less than a normal day of this article'.
    """
    art_mean = x.groupby("ARTICLE_ID", observed=True)["QUANTITY"].transform("mean")
    rel = (x["QUANTITY"] / art_mean).where(art_mean > 0)
    t = x[["STORE_ID", "DATE"]].assign(REL=rel.to_numpy())
    rows = {}
    for st, g in t.groupby("STORE_ID", observed=True):
        rows[st] = ts_features(g.groupby("DATE")["REL"].mean())
    F = pd.DataFrame.from_dict(rows, orient="index")
    F.index.name = "STORE_ID"
    g = t.groupby("STORE_ID", observed=True)["REL"].mean()
    F["SIZE_INDEX"] = np.log(g.clip(lower=1e-6))
    F["ZERO_SHARE"] = x.groupby("STORE_ID", observed=True)["IS_ZERO_FILLED"].mean()
    F = F.join(promo_features(x, "STORE_ID"))
    F["N_DAYS"] = x.groupby("STORE_ID", observed=True)["DATE"].nunique()
    F = F.reset_index()
    if d is not None:
        cols = [c for c in ("NUM_RESIDENTS", "SALES_AREA", "OPERATING_AREA") if c in d]
        F = F.merge(d.drop_duplicates("STORE_ID")[["STORE_ID"] + cols], on="STORE_ID", how="left")
    return F


def drop_short_history(F: pd.DataFrame, min_days: int = 730, col: str = "N_DAYS") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a feature table into stores with enough history and the ones set aside.

    Seasonality needs each month more than once and trend needs 2+ years, so a store with a short history
    would be clustered on unreliable features (and could form a 'short history' cluster, not a behaviour cluster).
    Returns (kept, set_aside).
    """
    keep = F[col] >= min_days
    return F[keep].reset_index(drop=True), F[~keep].reset_index(drop=True)


# ----------------------------------------------------------------------------- selection and scaling
@dataclass
class Prepared:
    """Result of `prepare_matrix`: the chosen features, what was dropped and why, and the scaled matrix."""
    raw: pd.DataFrame                      # transformed but unscaled, kept columns only
    scaled: pd.DataFrame                   # z-scores, what the algorithms see
    kept: list[str]
    dropped: dict = field(default_factory=dict)   # column -> (reason, partner or '', value)


def prepare_matrix(F: pd.DataFrame, features: list[str], id_col: str, corr_threshold: float = 0.85,
                   log_cols: tuple = (), prefer_keep: tuple = ()) -> Prepared:
    """Transform, drop redundant features, scale.

    1. log1p on skewed, non-negative columns (`log_cols`)
    2. missing values -> column median (rare; a short series gives NaN)
    3. constant columns are dropped
    4. of every pair with |r| > threshold the feature that is more correlated with the rest is dropped
       (redundant features double-count one behaviour and distort the distance); features in `prefer_keep`
       (the core behaviours) are kept when their partner is not one of them
    5. z-score (mean 0, std 1): K-Means and GMM both use distances/variances, so scale decides the result
    """
    X = F.set_index(id_col)[features].astype(float).copy()
    for c in log_cols:
        if c in X:
            X[c] = np.log1p(X[c].clip(lower=0))
    X = X.fillna(X.median())
    dropped: dict = {}
    for c in list(X.columns):
        if X[c].std(ddof=0) < 1e-12:
            dropped[c] = ("constant", "", 0.0)
            X = X.drop(columns=c)
    while X.shape[1] > 1:
        C = X.corr().abs()
        M = C.to_numpy().copy()
        np.fill_diagonal(M, 0)
        a, b = np.unravel_index(np.argmax(M), M.shape)
        r = M[a, b]
        if r <= corr_threshold:
            break
        ca, cb = C.columns[a], C.columns[b]
        drop = ca if M[a].mean() >= M[b].mean() else cb
        keep = cb if drop == ca else ca
        if drop in prefer_keep and keep not in prefer_keep:
            drop, keep = keep, drop
        dropped[drop] = ("correlated", keep, float(r))
        X = X.drop(columns=drop)
    Z = (X - X.mean()) / X.std(ddof=0)
    return Prepared(raw=X, scaled=Z, kept=list(X.columns), dropped=dropped)