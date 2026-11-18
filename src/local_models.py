"""Week 4, Part 2: candidate models for one store-article series, all trained on target days known at the origin day.

Every candidate is trained once on the rows whose target day is not later than the day before the first forecast origin
and then forecasts the whole period (no retraining inside the period), the same set-up as in Week 3."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.local_baselines import bias
from src.local_selection import usable_rows, wmape

# name -> (kind, loss, which features). kind "hgb" = gradient boosting, "ridge" = regularised linear model
CANDIDATES = {
    "boosting, squared error, selected features": ("hgb", "squared_error", "selected"),
    "boosting, squared error, all features": ("hgb", "squared_error", "all"),
    "boosting, Poisson, selected features": ("hgb", "poisson", "selected"),
    "boosting, Poisson, all features": ("hgb", "poisson", "all"),
    "ridge regression, selected features": ("ridge", None, "selected"),
}
NON_FEATURES = ("y", "target_date", "store", "article")


def make_estimator(kind: str, loss: str | None, seed: int = 0):
    if kind == "hgb":
        return HistGradientBoostingRegressor(loss=loss, max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                             min_samples_leaf=20, l2_regularization=1.0, random_state=seed)
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), Ridge(alpha=10.0))


def design(G: pd.DataFrame, cols: list[str], kind: str) -> pd.DataFrame:
    """Feature matrix. The linear model gets the weekday as one 0/1 column per day, trees read it as a number."""
    X = G[cols].astype(float)
    if kind == "ridge" and "weekday" in cols:
        for d in range(1, 7):
            X[f"dow_{d}"] = (G["weekday"] == d).astype(float)
        X = X.drop(columns="weekday")
    return X


def fit_series(name: str, G: pd.DataFrame, selected: list[str], all_cols: list[str], start, h: int = 3, seed: int = 0) -> dict:
    """Train on target days up to `start - h days` (all that is known when the first forecast of the period is made).
    Returns the fitted model with the columns it needs, so it can forecast later and be explained (SHAP)."""
    kind, loss, which = CANDIDATES[name]
    cols = selected if which == "selected" else all_cols
    train = usable_rows(G, pd.Timestamp(start) - pd.Timedelta(days=h))
    if len(train) < 100:
        raise ValueError("not enough rows to train")
    y = train["y"].clip(lower=0) if loss == "poisson" else train["y"]            # Poisson needs y >= 0; negative sales are returns
    m = make_estimator(kind, loss, seed).fit(design(train, cols, kind), y)
    return {"model": m, "cols": cols, "kind": kind, "name": name, "n_train": len(train), "train_end": train["target_date"].max()}


def predict_series(fit: dict, G: pd.DataFrame, start, end) -> pd.DataFrame:
    """Forecast the target days in [start, end] (days with a real target only)."""
    target = usable_rows(G)[lambda d: (d["target_date"] >= pd.Timestamp(start)) & (d["target_date"] <= pd.Timestamp(end))]
    if target.empty:
        raise ValueError("nothing to forecast")
    pred = np.clip(fit["model"].predict(design(target, fit["cols"], fit["kind"])), 0, None)
    return pd.DataFrame({"store": target["store"], "article": target["article"], "target_date": target["target_date"],
                         "y": target["y"], "forecast": pred}, index=target.index)


def fit_predict(name: str, G: pd.DataFrame, selected: list[str], all_cols: list[str], start, end, h: int = 3, seed: int = 0) -> pd.DataFrame:
    return predict_series(fit_series(name, G, selected, all_cols, start, h, seed), G, start, end)


def score(df: pd.DataFrame, col: str = "forecast") -> pd.Series:
    return pd.Series({"WMAPE": wmape(df["y"], df[col]), "BIAS": bias(df["y"], df[col])})