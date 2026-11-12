"""Supervised forecasting helpers for week 3: a scaled linear regression per article and horizon.
Everything that is learned (scaler, coefficients) is fitted on the TRAINING rows only."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import forecasting as FC


def make_linear() -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("lr", LinearRegression())])


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, cols: list[str], make_model=make_linear, unit: str | None = None):
    """Fit on train, predict test. Returns (fitted model, raw prediction, post-processed prediction)."""
    model = make_model().fit(train[cols], train["target"])
    raw = model.predict(test[cols])
    return model, raw, FC.postprocess(raw, unit)


def standardized_coefficients(model: Pipeline, cols: list[str]) -> pd.Series:
    """Coefficients on standardised features: comparable in size across features."""
    return pd.Series(model.named_steps["lr"].coef_, index=cols)


def make_lad():
    """Linear model with absolute-error (median) loss: fits the conditional median, which matches WMAPE better than the mean.
    The target is standardised only to keep the solver well conditioned; the quantile loss itself is scale-free."""
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.linear_model import QuantileRegressor
    return TransformedTargetRegressor(
        regressor=Pipeline([("scale", StandardScaler()), ("lr", QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs"))]),
        transformer=StandardScaler())


# ---------------------------------------------------------------- gradient boosting (week 3, part 4)
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor

HGB_PARAMS = dict(learning_rate=0.05, max_iter=300, max_depth=3, min_samples_leaf=20, l2_regularization=1.0,
                  early_stopping=False,          # sklearn's early stopping splits randomly: it would look into the future
                  random_state=0)


class ScaledRegressor(BaseEstimator, RegressorMixin):
    """Predict the ratio target / recent level instead of the target, then multiply back.

    Trees cannot predict outside the range of targets they saw in training; a ratio is scale-free, so a level change
    (a shrinking article, a season that is stronger than before) does not leave the range. The fit is weighted by the scale,
    so the loss still equals the absolute error in the original units (what WMAPE measures). The floor is learned from
    the training targets only."""

    def __init__(self, base=None, scale_col="roll_mean_28", floor_share=0.01):
        self.base, self.scale_col, self.floor_share = base, scale_col, floor_share

    def _scale(self, X):
        return np.maximum(np.asarray(X[self.scale_col], dtype=float), self.floor_)

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        self.floor_ = max(self.floor_share * float(y.mean()), 1e-9)
        s = self._scale(X)
        self.model_ = self.base.fit(X, y / s, sample_weight=s)
        return self

    def predict(self, X):
        return self.model_.predict(X) * self._scale(X)


def make_hgb(loss: str = "absolute_error", ratio: bool = False, **params):
    """Gradient boosting. loss: 'squared_error' (mean) or 'absolute_error' (median). ratio=True: see ScaledRegressor."""
    base = HistGradientBoostingRegressor(loss=loss, **{**HGB_PARAMS, **params})
    return ScaledRegressor(base) if ratio else base


# ---------------------------------------------------------------- expanding-window validation inside the training data
def expanding_window_folds(g: pd.DataFrame, cols: list[str], makers: dict, edges: list, unit: str | None = None, min_train: int = 100):
    """Time-series validation. `edges` are increasing dates e0 < e1 < ...; fold i is fitted on rows whose TARGET date is
    before e_i and validated on target dates in [e_i, e_{i+1}). Rows on chain-closed target days are not scored.
    `makers` maps a name to a function returning a fresh model. Returns a list of (validation rows, {name: prediction})."""
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        tr = g[g["target_date"] < lo]
        va = g[(g["target_date"] >= lo) & (g["target_date"] < hi) & ~g["target_chain_closed"]]
        if len(tr) < min_train or len(va) == 0:
            continue
        preds = {name: FC.postprocess(mk().fit(tr[cols], tr["target"]).predict(va[cols]), unit) for name, mk in makers.items()}
        out.append((va, preds))
    return out