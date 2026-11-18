"""SHAP explanations for the local models.

The models use the Poisson loss, so the model output is a rate on a log scale: log(forecast) = base value + sum of the SHAP values of the day.
A SHAP value of +0.3 therefore multiplies the forecast by exp(0.3) = 1.35, and a value of -0.3 by 0.74."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import local_cold_start as CS
from src.local_models import design
from src.local_selection import usable_rows

GROUP_RULES = [
    ("promotion of the target day", ("is_promo", "promo_run_len", "promo_start", "n_promos", "discount_pct")),
    ("promotion history", ("promo_days_last28", "days_since_promo")),
    ("price of the target day", ("regular_price", "effective_price", "price_ratio", "price_change_vs_today")),
    ("opening and listing", ("target_closed", "prev_day_closed", "days_since_closed", "target_not_offered")),
    ("calendar", ("weekday", "day_of_month", "season_sin", "season_cos", "week_sin", "week_cos")),
    ("store and article", ("store_code", "article_code", "store_residents", "store_sales_area", "store_operating_area", "store_age")),
]


def feature_group(name: str) -> str:
    for g, names in GROUP_RULES:
        if name in names or (g == "calendar" and name.startswith("dow_")):
            return g
    return "sales history"          # lags, rolling statistics, same-weekday mean, year-ago value


def explain_series(fit: dict, G: pd.DataFrame, start, end, pooled: bool = False) -> dict:
    """SHAP values of one fitted model on the open target days in [start, end]. pooled=True for the relative model of the new store."""
    import shap
    if fit.get("kind", "hgb") != "hgb":
        raise ValueError(f"SHAP with the tree explainer needs a boosting model, got '{fit.get('name', fit.get('kind'))}'")
    T = usable_rows(G)[lambda d: (d["target_date"] >= pd.Timestamp(start)) & (d["target_date"] <= pd.Timestamp(end))]
    X = CS.relative_design(T, fit["cols"])[0] if pooled else design(T, fit["cols"], fit["kind"])
    ex = shap.TreeExplainer(fit["model"])
    sv = ex.shap_values(X)
    base = float(np.ravel(ex.expected_value)[0])
    raw = base + sv.sum(axis=1)
    if not np.allclose(np.exp(raw), fit["model"].predict(X), rtol=1e-4, atol=1e-6):
        raise AssertionError("SHAP values do not add up to the model output")
    return {"X": X, "shap": pd.DataFrame(sv, columns=X.columns, index=X.index), "base": base,
            "pred": pd.Series(fit["model"].predict(X), index=X.index), "target_date": T["target_date"], "y": T["y"]}


def importance_table(exp: dict) -> pd.DataFrame:
    m = exp["shap"].abs().mean().sort_values(ascending=False)
    return pd.DataFrame({"mean_abs_shap": m, "typical_factor": np.exp(m), "group": [feature_group(c) for c in m.index]})


def group_table(exp: dict) -> pd.DataFrame:
    t = importance_table(exp).groupby("group")["mean_abs_shap"].sum().sort_values(ascending=False)
    return (t / t.sum()).rename("share of total |SHAP|").to_frame()