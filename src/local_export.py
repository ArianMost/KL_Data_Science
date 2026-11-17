"""one table with the test-year actuals and T+3 forecasts of all 15 series, for the dashboard.

One row per series and target day, including days on which the store was closed or the article not offered: there the
forecast is 0 (rule from Part 1) and the row is marked, so the dashboard can draw the whole year but score only open days."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.local_baselines import bias
from src.local_selection import wmape

COLUMNS = ["store", "article", "target_date", "origin_date", "status", "actual", "forecast", "baseline", "model", "cold_start_phase"]


def prediction_table(feats: pd.DataFrame, preds: pd.DataFrame, start, end, model_label) -> pd.DataFrame:
    """feats: Part 1 table (index origin_date). preds: store, article, target_date, y, forecast, baseline, age_days.
    model_label: function (store, article) -> text."""
    F = feats.reset_index().rename(columns={feats.index.name or "index": "origin_date"})
    F = F[(F["target_date"] >= pd.Timestamp(start)) & (F["target_date"] <= pd.Timestamp(end))]
    status = np.where(F["target_closed"].fillna(0) == 1, "closed", np.where(F["target_not_offered"].fillna(0) == 1, "not offered", "open"))
    base = F[["store", "article", "target_date", "origin_date", "y"]].assign(status=status)
    P = preds[["store", "article", "target_date", "forecast", "baseline", "age_days"]]
    out = base.merge(P, on=["store", "article", "target_date"], how="left")
    shut = out["status"] != "open"
    out.loc[shut, ["forecast", "baseline"]] = 0.0                                   # closed or not offered: forecast 0
    out = out[~(out["status"].eq("open") & out["forecast"].isna())]                  # open days without forecast cannot be scored
    out["actual"] = out["y"].where(~shut, 0.0)
    out["model"] = [model_label(s, a) for s, a in zip(out["store"], out["article"])]
    out["cold_start_phase"] = out["age_days"].le(28).fillna(False)
    return out[COLUMNS].sort_values(["store", "article", "target_date"]).reset_index(drop=True)


def score_open_days(df: pd.DataFrame, col: str = "forecast") -> pd.Series:
    d = df[df["status"] == "open"]
    return pd.Series({"WMAPE": wmape(d["actual"], d[col]), "BIAS": bias(d["actual"], d[col])})