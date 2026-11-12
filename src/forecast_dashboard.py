"""Data helpers for the forecast dashboard (Week 3, Part 5). No Streamlit in here, so they can be tested.

Reads the files written by notebooks/08_forecasting_part4.ipynb:
  advanced_predictions.parquet   actuals + final model, default boosting, linear benchmark, best baseline
  advanced_all_variants.parquet  (optional) every boosting variant, among them the tuned one (bonus)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src import metrics as M

# column in the predictions table -> label shown to the user
MODELS = {
    "forecast_advanced": "Final model (blend)",
    "forecast_gbm_default": "Boosting, default",
    "forecast_tuned": "Boosting, tuned",
    "forecast_linear": "Linear regression",
    "forecast_baseline": "Best baseline",
}


def load_predictions(directory: str | Path) -> pd.DataFrame | None:
    """One row per article, horizon and target date; one column per model. None if the file is missing."""
    d = Path(directory)
    f = d / "advanced_predictions.parquet"
    if not f.exists():
        return None
    df = pd.read_parquet(f)
    df["target_date"] = pd.to_datetime(df["target_date"])
    v = d / "advanced_all_variants.parquet"
    if v.exists():  # bonus: tuned boosting predictions, joined on the same key
        av = pd.read_parquet(v)
        av = av[av["variant"] == "hgb_tuned"]
        if len(av):
            av = av.assign(target_date=pd.to_datetime(av["target_date"]))
            av = av[["article", "horizon", "target_date", "forecast"]].rename(columns={"forecast": "forecast_tuned"})
            df = df.merge(av, on=["article", "horizon", "target_date"], how="left")
    return df.sort_values(["article", "horizon", "target_date"]).reset_index(drop=True)


def available_models(df: pd.DataFrame) -> dict[str, str]:
    return {c: lab for c, lab in MODELS.items() if c in df and df[c].notna().any()}


def select(df: pd.DataFrame, article: str, horizon: int, start=None, end=None, exclude_closed: bool = True) -> pd.DataFrame:
    """Rows of one article and horizon inside the date range; optionally without days when all stores were closed."""
    d = df[(df["article"] == article) & (df["horizon"] == horizon)]
    if start is not None:
        d = d[d["target_date"] >= pd.Timestamp(start)]
    if end is not None:
        d = d[d["target_date"] <= pd.Timestamp(end)]
    if exclude_closed and "target_chain_closed" in d:
        d = d[~d["target_chain_closed"].astype(bool)]
    return d


def score(d: pd.DataFrame, col: str) -> dict:
    """WMAPE and BIAS of one model column over the given rows."""
    ok = d[col].notna()
    return M.evaluate(d.loc[ok, "target"], d.loc[ok, col])


def metrics_table(df: pd.DataFrame, article: str, start=None, end=None, exclude_closed: bool = True) -> pd.DataFrame:
    """WMAPE and BIAS for every model and both horizons, for the article and date range."""
    rows = []
    for col, label in available_models(df).items():
        row = {"Model": label}
        for h in sorted(df["horizon"].unique()):
            d = select(df, article, h, start, end, exclude_closed)
            s = score(d, col) if len(d) else {"wmape": np.nan, "bias": np.nan}
            row[f"WMAPE T+{h}"], row[f"BIAS T+{h}"] = s["wmape"], s["bias"]
        rows.append(row)
    return pd.DataFrame(rows)


def monthly_wmape(d: pd.DataFrame, col: str) -> pd.Series:
    """WMAPE per calendar month (months where nothing was sold are dropped)."""
    g = d.assign(month=d["target_date"].dt.to_period("M").dt.to_timestamp())
    return g.groupby("month").apply(lambda x: M.wmape(x["target"], x[col]), include_groups=False).dropna()


def forecast_ratio(bias_value: float) -> float:
    """Forecast / actual implied by a BIAS: (1 + BIAS) / (1 - BIAS). BIAS -0.2 -> forecast is 67% of actual."""
    return (1 + bias_value) / (1 - bias_value)


def export_frame(df: pd.DataFrame, article: str, model_col: str, start=None, end=None) -> pd.DataFrame:
    """Wide table for the CSV download: one row per target date, actual and the T+2 and T+7 forecast of one model."""
    parts = []
    for h in sorted(df["horizon"].unique()):
        d = select(df, article, h, start, end, exclude_closed=False)
        parts.append(d.set_index("target_date")[["target", model_col]].rename(columns={model_col: f"forecast_T+{h}"}))
    out = pd.concat(parts, axis=1)
    out = out.loc[:, ~out.columns.duplicated()].rename(columns={"target": "actual"})
    for h in sorted(df["horizon"].unique()):
        out[f"abs_error_T+{h}"] = (out["actual"] - out[f"forecast_T+{h}"]).abs()
    out.insert(0, "article", article)
    out = out.reset_index().rename(columns={"target_date": "date"})
    num = out.select_dtypes("number").columns
    out[num] = out[num].round(3)
    return out