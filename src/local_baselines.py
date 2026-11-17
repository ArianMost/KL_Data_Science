
"""naive baselines for the T+3 store-article forecasts.
 
Every baseline is read from columns of the feature table that only use days up to the origin day t, so a baseline
forecast is something a planner could really have made on day t. Where the preferred history is missing
(a closed day, the first weeks of a series) the next one in the chain is used."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.local_selection import usable_rows, wmape


BASELINES = {
    "same weekday last week": ["lag_4", "wkday_mean4", "roll_mean_7", "lag_0"],       # lag_4 = sales on target day minus 7
    "mean of the last 4 same weekdays": ["wkday_mean4", "lag_4", "roll_mean_7", "lag_0"],
    "mean of the last 7 days": ["roll_mean_7", "wkday_mean4", "lag_4", "lag_0"],
}


def bias(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float((p - y).sum() / max((p + y).sum(), 1e-9))


def baseline_forecast(X: pd.DataFrame, name: str) -> pd.Series:
    """First available value along the fallback chain; NaN only if the whole chain is missing."""
    out = pd.Series(np.nan, index=X.index, dtype=float)
    for c in BASELINES[name]:
        out = out.fillna(X[c].astype(float))
    return out.rename(name)


def period(X: pd.DataFrame, start, end) -> pd.DataFrame:
    return usable_rows(X)[lambda d: (d["target_date"] >= pd.Timestamp(start)) & (d["target_date"] <= pd.Timestamp(end))]


def score_baselines(feats: pd.DataFrame, start, end) -> pd.DataFrame:
    """WMAPE and BIAS of every baseline in every series for target days in [start, end]; rows without a forecast are counted."""
    rows = []
    for (st, art), g in feats.groupby(["store", "article"], sort=True):
        P = period(g, start, end)
        for name in BASELINES:
            f = baseline_forecast(P, name)
            ok = f.notna()
            rows.append({"store": st, "article": art, "baseline": name, "n_days": int(ok.sum()), "n_no_forecast": int((~ok).sum()),
                         "WMAPE": wmape(P.loc[ok, "y"], f[ok]) if ok.any() else np.nan,
                         "BIAS": bias(P.loc[ok, "y"], f[ok]) if ok.any() else np.nan})
    return pd.DataFrame(rows)


def choose_baselines(valid: pd.DataFrame, min_days: int = 200) -> dict:
    """Best baseline per series by validation WMAPE. A series with too few validation days (store 2250) takes the
    baseline most often chosen for the same article. Chosen on validation, so the test year never influences it."""
    best = {}
    ok = valid[valid["n_days"] >= min_days]
    for (st, art), g in ok.groupby(["store", "article"]):
        best[(st, art)] = g.sort_values("WMAPE").iloc[0]["baseline"]
    for (st, art) in valid.groupby(["store", "article"]).groups:
        if (st, art) not in best:
            peers = [v for (s, a), v in best.items() if a == art]
            best[(st, art)] = pd.Series(peers).mode().iloc[0]
    return dict(sorted(best.items()))