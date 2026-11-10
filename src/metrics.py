"""Retail forecast metrics used by every week-3 part: WMAPE and BIAS (formulas from the task)."""
from __future__ import annotations

import numpy as np


def _arr(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def wmape(actual, forecast) -> float:
    """sum|actual - forecast| / sum|actual|. 0 = perfect. NaN if the actual sales sum to zero."""
    a, f = _arr(actual), _arr(forecast)
    den = np.abs(a).sum()
    return float(np.abs(a - f).sum() / den) if den > 0 else float("nan")
