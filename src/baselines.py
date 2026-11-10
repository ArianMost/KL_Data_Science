"""Simple baselines for direct forecasting. They read the feature table of one horizon (one row per origin day)
and use only columns that are known at the origin day, so they cannot leak."""
from __future__ import annotations

import math

import pandas as pd

BASELINES = ("naive_last_value", "seasonal_naive_weekly", "weekday_mean_4w")


def seasonal_lag_column(h: int) -> str:
    """Lag column holding the same weekday as the target day, from the latest week already past at the origin.
    Target day = t + h; same weekday one or more weeks earlier = t + h - 7k; the smallest k with 7k >= h gives lag 7k - h."""
    return f"lag_{7 * math.ceil(h / 7) - h}"


def baseline_forecast(F: pd.DataFrame, h: int, name: str) -> pd.Series:
    if name == "naive_last_value":              # tomorrow looks like today
        return F["lag_0"]
    if name == "seasonal_naive_weekly":         # the same weekday, last week
        return F[seasonal_lag_column(h)]
    if name == "weekday_mean_4w":               # the same weekday, average of the last four weeks
        return F["wkday_mean4"]
    raise ValueError(f"unknown baseline {name!r}; choose from {BASELINES}")