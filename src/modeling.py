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
