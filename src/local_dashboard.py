"""Week 4, Part 4: data helpers for the local-forecast dashboard view (store-article level, T+3). No Streamlit in here.

Reads the files written by notebooks/10 and 11 (directory data/processed/week4/):
  local_t3_predictions.parquet        test-year actuals and T+3 forecasts (columns of src.local_export.COLUMNS)
  local_t3_feature_importance.parquet mean |SHAP| per feature, store and article (optional)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.local_baselines import bias
from src.local_selection import wmape

PRED_FILE, IMP_FILE = "local_t3_predictions.parquet", "local_t3_feature_importance.parquet"


def load_local(directory: str | Path) -> tuple[pd.DataFrame, pd.DataFrame | None] | None:
    """(predictions, importance or None); None if the predictions file is missing. Store ids are text everywhere."""
    d = Path(directory)
    if not (d / PRED_FILE).exists():
        return None
    p = pd.read_parquet(d / PRED_FILE)
    p["store"] = p["store"].astype(str)
    p["target_date"] = pd.to_datetime(p["target_date"])
    p["origin_date"] = pd.to_datetime(p["origin_date"])
    imp = None
    if (d / IMP_FILE).exists():
        imp = pd.read_parquet(d / IMP_FILE)
        imp["store"] = imp["store"].astype(str)
    return p.sort_values(["article", "store", "target_date"]).reset_index(drop=True), imp


def stores_by_article(p: pd.DataFrame) -> dict[str, list[str]]:
    return {a: sorted(g["store"].unique(), key=lambda s: (len(s), s)) for a, g in p.groupby("article", sort=True)}


def select(p: pd.DataFrame, store: str, article: str, start=None, end=None, open_only: bool = True,
           skip_opening: bool = False) -> pd.DataFrame:
    """Rows of one series inside the date range. open_only drops closed and not-offered days (the scoring rule of Part 1).
    skip_opening drops the first 4 weeks of a new store (the cold-start phase)."""
    d = p[(p["store"] == str(store)) & (p["article"] == article)]
    if start is not None:
        d = d[d["target_date"] >= pd.Timestamp(start)]
    if end is not None:
        d = d[d["target_date"] <= pd.Timestamp(end)]
    if open_only:
        d = d[d["status"] == "open"]
    if skip_opening:
        d = d[~d["cold_start_phase"].fillna(False).astype(bool)]
    return d


def score(d: pd.DataFrame, col: str = "forecast") -> dict:
    """WMAPE and BIAS of one forecast column over the given rows (NaN if there are none)."""
    if d.empty:
        return {"wmape": np.nan, "bias": np.nan}
    return {"wmape": wmape(d["actual"], d[col]), "bias": bias(d["actual"], d[col])}


def forecast_ratio(b: float) -> float:
    """Forecast / actual implied by a BIAS: (1 + BIAS) / (1 - BIAS)."""
    return (1 + b) / (1 - b)


def monthly_wmape(d: pd.DataFrame, col: str = "forecast") -> pd.Series:
    g = d.assign(month=d["target_date"].dt.to_period("M").dt.to_timestamp())
    return g.groupby("month").apply(lambda x: wmape(x["actual"], x[col]) if x["actual"].sum() > 0 else np.nan,
                                    include_groups=False).dropna()


def importance(imp: pd.DataFrame | None, store: str, article: str, n: int = 12) -> pd.DataFrame:
    """Top n features of the series by mean |SHAP|, with the factor they typically move the forecast by."""
    if imp is None:
        return pd.DataFrame()
    t = imp[(imp["store"] == str(store)) & (imp["article"] == article)]
    return t.sort_values("mean_abs_shap", ascending=False).head(n).reset_index(drop=True)


def group_shares(imp: pd.DataFrame | None, store: str, article: str) -> pd.Series:
    if imp is None:
        return pd.Series(dtype=float)
    t = imp[(imp["store"] == str(store)) & (imp["article"] == article)].groupby("group")["mean_abs_shap"].sum()
    return (t / t.sum()).sort_values(ascending=False) if t.sum() > 0 else t


def export_frame(p: pd.DataFrame, store: str, article: str, start=None, end=None) -> pd.DataFrame:
    """CSV download: every day of the period (closed days included, marked by status), with the absolute error on open days."""
    d = select(p, store, article, start, end, open_only=False).copy()
    d["abs_error"] = np.where(d["status"] == "open", (d["actual"] - d["forecast"]).abs(), np.nan)
    d["target_date"], d["origin_date"] = d["target_date"].dt.date, d["origin_date"].dt.date
    num = d.select_dtypes("number").columns
    d[num] = d[num].round(3)
    return d.reset_index(drop=True)