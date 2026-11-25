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


def fit_window(G: pd.DataFrame, cols: list[str], first_target, h: int = 3, window_days: int | None = None, seed: int = 0,
               half_life_days: float | None = None) -> dict:
    """Poisson boosting trained on the target days known when the forecast of `first_target` is made, optionally only the last `window_days`.
    half_life_days: weight of a training day halves every this many days back from the last known target day (None = equal weights)."""
    cutoff = pd.Timestamp(first_target) - pd.Timedelta(days=h)
    T = usable_rows(G, cutoff)
    if window_days is not None:
        T = T[T["target_date"] > cutoff - pd.Timedelta(days=window_days)]
    if len(T) < MIN_ROWS:
        raise ValueError("not enough rows to train")
    w = None if half_life_days is None else 0.5 ** ((cutoff - T["target_date"]).dt.days.clip(lower=0) / float(half_life_days)).to_numpy()
    m = LM.make_estimator("hgb", "poisson", seed).fit(LM.design(T, cols, "hgb"), T["y"].clip(lower=0), sample_weight=w)
    return {"model": m, "cols": cols, "kind": "hgb", "name": MODEL, "n_train": len(T), "train_end": T["target_date"].max()}


def refit_starts(start, end, every: int | None) -> list[pd.Timestamp]:
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    return [s] if every is None else list(pd.date_range(s, e, freq=f"{int(every)}D"))


def backtest(G: pd.DataFrame, cols: list[str], start, end, every: int | None, window_days: int | None, h: int = 3, seed: int = 0,
             half_life_days: float | None = None):
    """Forecast every open target day in [start, end] with the strategy. Returns (forecast table, cost summary)."""
    starts = refit_starts(start, end, every)
    ends = [s - pd.Timedelta(days=1) for s in starts[1:]] + [pd.Timestamp(end)]
    t0 = time.perf_counter()
    parts, fit, n_fits, rows_fitted, skipped = [], None, 0, 0, 0
    for a, b in zip(starts, ends):
        try:
            fit = fit_window(G, cols, a, h, window_days, seed, half_life_days)
            n_fits += 1
            rows_fitted += fit["n_train"]
        except ValueError:
            skipped += 1
            if fit is None:
                continue                                   # nothing to forecast with yet
        try:
            parts.append(LM.predict_series(fit, G, a, b))
        except ValueError:                                  # block without any open day
            continue
    out = pd.concat(parts) if parts else pd.DataFrame(columns=["store", "article", "target_date", "y", "forecast"])
    cost = {"n_fits": n_fits, "skipped_refits": skipped, "rows_fitted": rows_fitted,
            "mean_train_rows": rows_fitted / max(n_fits, 1), "seconds": time.perf_counter() - t0,
            "fits_per_year": n_fits * 365.25 / max((pd.Timestamp(end) - pd.Timestamp(start)).days + 1, 1)}
    return out, cost


def strategy_name(every: int | None, window_days: int | None) -> str:
    kind = "static" if every is None else ("expanding" if window_days is None else "rolling")
    freq = "never" if every is None else f"every {every} d"
    return f"{kind} | {freq} | " + ("all history" if window_days is None else f"last {window_days} d")


def grid(everys=(7, 30, 90), windows=(90, 180, 365, None)) -> list[tuple[int | None, int | None]]:
    """Static model (the Week 4 set-up) plus every combination of refit frequency and window."""
    return [(None, None)] + [(e, w) for e in everys for w in windows]


def run_grid(G: pd.DataFrame, cols: list[str], start, end, configs, h: int = 3, seed: int = 0) -> pd.DataFrame:
    """One row per strategy: WMAPE, BIAS and the cost of the refits, on open days of [start, end]."""
    from src.local_baselines import bias
    from src.local_selection import wmape
    rows = []
    for every, win in configs:
        out, cost = backtest(G, cols, start, end, every, win, h, seed)
        rows.append({"strategy": strategy_name(every, win), "every": every, "window_days": win, "n_days": len(out),
                     "WMAPE": wmape(out["y"], out["forecast"]) if len(out) else np.nan,
                     "BIAS": bias(out["y"], out["forecast"]) if len(out) else np.nan,
                     "abs_err": float((out["y"] - out["forecast"]).abs().sum()), "y_sum": float(out["y"].sum()),      # sums, so series can be pooled
                     "f_sum": float(out["forecast"].sum()), **cost})
    return pd.DataFrame(rows)


def pool(res: pd.DataFrame) -> pd.DataFrame:
    """Pool the series of every strategy (errors and sales summed first, as in Week 4): WMAPE, BIAS and the average cost per series."""
    g = res.groupby("strategy", sort=False)
    out = pd.DataFrame({"WMAPE": g["abs_err"].sum() / g["y_sum"].sum(),
                        "BIAS": (g["f_sum"].sum() - g["y_sum"].sum()) / (g["f_sum"].sum() + g["y_sum"].sum()),
                        "fits_per_year": g["fits_per_year"].mean(), "mean_train_rows": g["mean_train_rows"].mean(),
                        "seconds_per_series": g["seconds"].mean()})
    return out


def choose(pooled_val: pd.DataFrame, tol: float = 0.005, max_bias: float = 0.10) -> tuple[str, pd.DataFrame]:
    """Rule fixed before looking at the test year: among strategies with |BIAS| <= max_bias on validation, take those within `tol`
    (0.5 points) of the best WMAPE and pick the cheapest one (fewest refits per year, then the smallest training set)."""
    ok = pooled_val[pooled_val["BIAS"].abs() <= max_bias]
    close = ok[ok["WMAPE"] <= ok["WMAPE"].min() + tol]
    pick = close.sort_values(["fits_per_year", "mean_train_rows"]).index[0]
    return pick, close