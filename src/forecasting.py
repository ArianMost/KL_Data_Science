"""Week 3, Part 1: daily article series and a leak-free feature table for direct T+h forecasting.

Vocabulary used everywhere:
  origin t   the day we forecast FROM. Everything known up to and including day t may be used.
  horizon h  how many days ahead we forecast (2 or 7).
  target     the aggregated sales on day t + h.
A feature row belongs to its origin t. Its target date is t + h.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAGS = (0, 1, 2, 3, 4, 5, 6, 7, 13, 14, 21, 28)      # days back from the origin
ROLL_WINDOWS = (7, 14, 28)                             # windows that END at the origin
YEAR_LAG = 364                                         # same weekday one year before the target day
YEAR_HALF_WINDOW = 3                                   # +- days around that day, averaged


def find_article(d: pd.DataFrame, pattern: str, exact: str | None = None) -> str:
    """Return the one ARTICLE_NAME that contains `pattern` (case-insensitive). Several or none: raise with the candidates."""
    names = d["ARTICLE_NAME"].astype(str).drop_duplicates().sort_values()
    if exact is not None:
        if exact not in set(names):
            raise ValueError(f"'{exact}' is not an article name. Similar: {list(names[names.str.contains(pattern, case=False, regex=False)])}")
        return exact
    hits = names[names.str.contains(pattern, case=False, regex=False)]
    if len(hits) != 1:
        raise ValueError(f"pattern '{pattern}' matches {len(hits)} articles: {list(hits)}. Pass the exact name.")
    return hits.iloc[0]