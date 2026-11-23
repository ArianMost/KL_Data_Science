"""historical backtesting of retraining strategies for one store-article series, horizon T+3.

The model is the one chosen in Week 4 (Poisson boosting on all features, same settings). What changes is *when* it is refitted and
*on which data*:
  every   days between two refits (None = static: fitted once, before the period starts)
  window  days of training history, counted back from the last target day known at the refit (None = everything so far, "expanding")

A refit on origin day t may only use target days that are known by then (target day <= first forecast day - h). Each fitted model
forecasts the block of target days until the next refit. The static model with no window is exactly the Week 4 final model, which
the tests check. skforecast offers similar backtesting, but a direct T+3 forecast with our own open-day rule and our feature table is
simpler to keep leak-free with our own loop."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src import local_models as LM
from src.local_selection import usable_rows

MODEL = "boosting, Poisson, all features"
MIN_ROWS = 60                      # fewer training days than this: the refit is skipped and the previous model keeps forecasting


def grid(everys=(7, 30, 90), windows=(90, 180, 365, None)) -> list[tuple[int | None, int | None]]:
    """Static model (the Week 4 set-up) plus every combination of refit frequency and window."""
    return [(None, None)] + [(e, w) for e in everys for w in windows]


