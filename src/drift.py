"""Part 2: drift detection on the model inputs of one store-article series.

Question: are the days the model is about to forecast (current window) distributed like the days it knows (reference window)?

Reference = the same calendar days one year earlier. Sales are strongly seasonal, so comparing August with March would flag "drift" every
year. A year-ago window removes the season and leaves real changes (level, promotion habits, prices).

Per feature, two numbers are combined:
  PSI   population stability index, an effect size: sum over bins of (cur% - ref%) * ln(cur% / ref%). Bins are quantiles of the
        reference (5 by default), or the values themselves for flags and few distinct values. Common reading: < 0.10 stable,
        0.10 to 0.25 moderate, > 0.25 major.
  test  two-sample Kolmogorov-Smirnov test (continuous features, compares the whole distribution, no assumption about its shape) or
        chi-square test (flags and few distinct values), at the 1% level.
A feature is flagged only if PSI >= 0.10 AND the test is significant. The test alone flags almost everything once there are hundreds
of days (a shift that is far too small to matter is still significant); PSI alone is noisy for short windows (with 90 current and 365
reference days the PSI of two samples of the *same* distribution is about 0.05 with 5 bins). Together they ask for a shift that is both
real and large enough to care about. In a simulation of two samples from the same distribution (365 and 90 days) about 1% of features
are flagged. The dataset verdict needs 20% of the features flagged, so a few false alarms never raise it.

Monitored: sales history, promotion, promotion history and price features, plus the target (sales). Calendar, store and opening
features are left out: they are fixed by the date or the store and cannot drift in a way the model could not see coming."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.local_explain import feature_group
from src.local_selection import usable_rows

MONITORED_GROUPS = ("sales history", "promotion of the target day", "promotion history", "price of the target day")
PSI_MODERATE, PSI_MAJOR = 0.10, 0.25
SHARE_MODERATE, SHARE_MAJOR = 0.20, 0.50          # share of monitored features flagged -> dataset status
MIN_ROWS = 30
DISCRETE_MAX = 10                                 # up to this many distinct reference values: use the values as categories


def monitored_columns(cols) -> list[str]:
    return [c for c in cols if feature_group(c) in MONITORED_GROUPS]
