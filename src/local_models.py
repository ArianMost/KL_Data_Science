from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.local_baselines import bias
from src.local_selection import usable_rows, wmape


CANDIDATES = {
    "boosting, squared error, selected features": ("hgb", "squared_error", "selected"),
    "boosting, Poisson, selected features": ("hgb", "poisson", "selected"),
    "boosting, Poisson, all features": ("hgb", "poisson", "all"),
    "ridge regression, selected features": ("ridge", None, "selected"),
}


def make_estimator(kind: str, loss: Optional[str], seed: int = 0):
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


def fit_predict(name: str, G: pd.DataFrame, selected: list[str], all_cols: list[str], start, end, h: int = 3, seed: int = 0) -> pd.DataFrame:
    """Train on target days up to `start - h days`, forecast the target days in [start, end]. Returns y and forecast per origin day."""
    kind, loss, which = CANDIDATES[name]
    cols = selected if which == "selected" else all_cols
    train = usable_rows(G, pd.Timestamp(start) - pd.Timedelta(days=h))
    target = usable_rows(G)[lambda d: (d["target_date"] >= pd.Timestamp(start)) & (d["target_date"] <= pd.Timestamp(end))]
    if len(train) < 100 or target.empty:
        raise ValueError("not enough rows to train or to forecast")
    y = train["y"].clip(lower=0) if loss == "poisson" else train["y"]            # Poisson needs y >= 0; negative sales are returns
    m = make_estimator(kind, loss, seed).fit(design(train, cols, kind), y)
    pred = np.clip(m.predict(design(target, cols, kind)), 0, None)
    return pd.DataFrame({"store": target["store"], "article": target["article"], "target_date": target["target_date"],
                         "y": target["y"], "forecast": pred}, index=target.index)


def score(df: pd.DataFrame, col: str = "forecast") -> pd.Series:
    return pd.Series({"WMAPE": wmape(df["y"], df[col]), "BIAS": bias(df["y"], df[col])})