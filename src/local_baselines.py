import numpy as np
import pandas as pd

from src.baselines import baseline_forecast
from src.local_selection import usable_rows, wmape

BASELINES = {
    "same weekday last week": ["lag_4", "wkday_mean4", "roll_mean_7", "lag_0"],       # lag_4 = sales on target day minus 7
    "mean of the last 4 same weekdays": ["wkday_mean4", "lag_4", "roll_mean_7", "lag_0"],
    "mean of the last 7 days": ["roll_mean_7", "wkday_mean4", "lag_4", "lag_0"],
}


def bias(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float((p - y).sum() / max((p + y).sum(), 1e-9))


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