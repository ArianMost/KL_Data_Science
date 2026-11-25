"""Week 5, Part 2: drift detection on the model inputs of one store-article series.

Question: are the days the model is about to forecast (current window) distributed like the days it knows (reference window)?

Reference = the same calendar days one year earlier. Sales are strongly seasonal, so comparing August with March would flag "drift" every
year. A year-ago window removes the season and leaves real changes (level, promotion habits, prices).

Per feature, two numbers are combined:
  size  how far the distribution moved, in natural units (an effect size):
          continuous features: Wasserstein distance between the two samples divided by the mean of the reference *year* (the 365 days
          up to the end of the reference window), i.e. "the distribution moved by x% of the series' usual level". The mean of the year
          and not of the window: a seasonal article (watermelons) has almost no sales in the reference window at the start of its
          season, and dividing by that tiny mean made every season start look like a 300% shift (a 10% price rise gives about 0.10, a 30% rise in sales about 0.30);
          flags and counts with up to 10 distinct whole numbers: total variation distance between the two distributions
          (for a promotion flag: the change of the promotion share in percentage points).
        Reading: below 0.10 stable, 0.10 to 0.25 moderate, 0.25 and more major.
  test  two-sample Kolmogorov-Smirnov test (continuous, compares the whole distribution, no assumption about its shape) or chi-square
        test (flags and few distinct values), at the 1% level: is the shift more than chance?
A feature is flagged only if size >= 0.10 AND the test is significant. The population stability index (PSI) is reported for information
only. It was our first choice, but on this data it is not usable as the decision: its bins come from the reference quantiles, so any shift
of a narrow feature (a price 5% higher, sales 10% higher) puts all current values into the top bin and the PSI explodes (median 1.78 over
the features on the real series, price features flagged in 75% of the months). The dataset was "drifting" all the time.
Windows of about 90 days or more are needed: with 30 days the sampling noise of the size alone is about the 10% threshold.

Two levels of verdict. The per-feature rule above says *what* moved. It cannot say whether the shift is unusual: on the real series
every year differs from the year before by 12 to 40% in sales and by up to 12 points in the promotion share, so with a fixed 10% rule
every year pair (26 of 26, validation year included) was "drifting", and the model coped. The dataset verdict is therefore calibrated on the
series' own normal variation: the median shift over the monitored features in each 90-day window of the calibration year (the validation
year, against the year before it) gives the normal range. A window is "moderate" above the highest normal value and "major" above 1.5 times
it. The severity is reported as a multiple of the normal shift. The share of features flagged is kept as extra information.

Monitored: sales history, promotion, promotion history and price features, plus the target (sales). Calendar, store and opening
features are left out: they are fixed by the date or the store and cannot drift in a way the model could not see coming."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.local_explain import feature_group
from src.local_selection import usable_rows

MONITORED_GROUPS = ("sales history", "promotion of the target day", "promotion history", "price of the target day")
SIZE_MODERATE, SIZE_MAJOR = 0.10, 0.25
SHARE_MODERATE, SHARE_MAJOR = 0.20, 0.50          # share of monitored features flagged -> dataset status
MIN_ROWS = 60                                    # open days needed in each window (about 2 months)
MAJOR_FACTOR = 1.5                               # major = above this multiple of the highest normal value
MIN_BASELINE_WINDOWS = 6
DISCRETE_MAX = 10                                 # up to this many distinct whole-number reference values: use the values as categories


def monitored_columns(cols) -> list[str]:
    return [c for c in cols if feature_group(c) in MONITORED_GROUPS]


def ks_asymptotic(r: np.ndarray, c: np.ndarray) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov statistic and its asymptotic p-value (Smirnov). Needs about 30+ values per sample, as here (MIN_ROWS = 60).
    Used instead of scipy's ks_2samp, which printed numerical warnings on our data."""
    r, c = np.sort(r), np.sort(c)
    grid = np.concatenate([r, c])
    d = float(np.abs(np.searchsorted(r, grid, side="right") / len(r) - np.searchsorted(c, grid, side="right") / len(c)).max())
    return d, float(stats.kstwobign.sf(np.sqrt(len(r) * len(c) / (len(r) + len(c))) * d))


def psi_and_test(ref, cur, bins: int = 5, eps: float = 1e-4, scale=None) -> dict:
    """Size of the shift (see the module docstring), the PSI (information only), the p-value and the test used. `scale` = values whose mean is the
    usual level (default: the reference window itself). NaN where a feature has fewer than MIN_ROWS values in a window or is constant in the reference."""
    r, c = pd.Series(ref).dropna().to_numpy(float), pd.Series(cur).dropna().to_numpy(float)
    out = {"size": np.nan, "psi": np.nan, "p_value": np.nan, "test": "", "n_ref": len(r), "n_cur": len(c)}
    if len(r) < MIN_ROWS or len(c) < MIN_ROWS or np.unique(r).size < 2:
        return out
    vals = np.unique(r)
    if vals.size <= DISCRETE_MAX and np.all(vals == np.round(vals)):  # flags and few distinct whole numbers: the values are the bins
        cats = np.union1d(vals, np.unique(c))
        pr = np.array([(r == v).mean() for v in cats]); pc = np.array([(c == v).mean() for v in cats])
        table = np.array([[(r == v).sum() for v in cats], [(c == v).sum() for v in cats]])
        table = table[:, table.sum(axis=0) > 0]
        p = stats.chi2_contingency(table)[1] if table.shape[1] > 1 else 1.0
        out["test"] = "chi-square"
        out["size"] = float(0.5 * np.abs(pc - pr).sum())             # total variation distance
    else:
        edges = np.unique(np.quantile(r, np.linspace(0, 1, bins + 1)[1:-1]))
        idx_r, idx_c = np.searchsorted(edges, r, side="right"), np.searchsorted(edges, c, side="right")
        k = len(edges) + 1
        pr = np.bincount(idx_r, minlength=k) / len(r); pc = np.bincount(idx_c, minlength=k) / len(c)
        p = ks_asymptotic(r, c)[1]
        out["test"] = "KS"
        base = r if scale is None else pd.Series(scale).dropna().to_numpy(float)
        usual = np.abs(base).mean() if len(base) else 0.0
        usual = usual if usual > 1e-9 else (r.std() if r.std() > 1e-9 else 1.0)
        out["size"] = float(stats.wasserstein_distance(r, c) / usual)  # how far the distribution moved, as a share of its usual level
    pr, pc = np.clip(pr, eps, None), np.clip(pc, eps, None)
    out["psi"], out["p_value"] = float(((pc - pr) * np.log(pc / pr)).sum()), float(p)
    return out


def level(size: float) -> str:
    return "n/a" if pd.isna(size) else ("major" if size >= SIZE_MAJOR else ("moderate" if size >= SIZE_MODERATE else "stable"))


def feature_drift(ref: pd.DataFrame, cur: pd.DataFrame, cols: list[str], bins: int = 5, alpha: float = 0.01,
                  scale_ref: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per feature: size of the shift, p-value, whether it is flagged, level, PSI (information), means in both windows."""
    rows = []
    for c in cols:
        r = psi_and_test(ref[c], cur[c], bins, scale=None if scale_ref is None else scale_ref[c])
        rows.append({"feature": c, "group": feature_group(c), **r, "mean_ref": pd.Series(ref[c]).mean(), "mean_cur": pd.Series(cur[c]).mean()})
    t = pd.DataFrame(rows)
    t["flagged"] = (t["size"] >= SIZE_MODERATE) & (t["p_value"] < alpha)
    t["level"] = [level(x) if f else ("n/a" if pd.isna(x) else "stable") for x, f in zip(t["size"], t["flagged"])]
    return t.sort_values("size", ascending=False, na_position="last").reset_index(drop=True)


def summarize(table: pd.DataFrame, target: dict | None = None) -> dict:
    """Dataset-level verdict. share = flagged features / testable features. Status: stable, moderate drift or major drift."""
    ok = table[table["size"].notna()]
    share = float(ok["flagged"].mean()) if len(ok) else np.nan
    major = float((ok["level"] == "major").mean()) if len(ok) else np.nan
    status = "unknown" if pd.isna(share) else ("major" if share >= SHARE_MAJOR else ("moderate" if share >= SHARE_MODERATE else "stable"))
    return {"status": status, "share_flagged": share, "share_major": major, "n_features": len(ok),
            "median_size": float(ok["size"].median()) if len(ok) else np.nan, "max_size": float(ok["size"].max()) if len(ok) else np.nan,
            "by_group": ok.groupby("group")["flagged"].mean().to_dict(), "target_size": (target or {}).get("size", np.nan),
            "target_flagged": bool((target or {}).get("flagged", False))}


def target_drift(ref: pd.DataFrame, cur: pd.DataFrame, alpha: float = 0.01, scale_ref: pd.DataFrame | None = None) -> dict:
    r = psi_and_test(ref["y"], cur["y"], scale=None if scale_ref is None else scale_ref["y"])
    r["flagged"] = bool(pd.notna(r["size"]) and r["size"] >= SIZE_MODERATE and r["p_value"] < alpha)
    return r


def windows(G: pd.DataFrame, start, end, years_back: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(reference, current) rows of one series: open days whose target day is in [start, end], and the same calendar days years_back earlier."""
    U = usable_rows(G)
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    cur = U[(U["target_date"] >= s) & (U["target_date"] <= e)]
    off = pd.DateOffset(years=years_back)
    ref = U[(U["target_date"] >= s - off) & (U["target_date"] <= e - off)]
    return ref, cur


def calibrate(G: pd.DataFrame, cols: list[str], start, end, window_days: int = 90, step: str = "MS") -> dict | None:
    """Normal variation of a series: the median shift over the monitored features in every 90-day window ending at a month end of [start, end]
    (the calibration year), each against the same days a year earlier. None if fewer than MIN_BASELINE_WINDOWS windows are testable."""
    tl = timeline(G, cols, start, end, window_days, step)
    sc = tl["median_size"].dropna()
    if len(sc) < MIN_BASELINE_WINDOWS:
        return None
    return {"median": float(sc.median()), "max": float(sc.max()), "n_windows": int(len(sc))}


def calibrated_status(score: float, base: dict | None) -> str:
    """stable: within the normal range; moderate: above the highest normal value; major: above MAJOR_FACTOR times it."""
    if base is None or pd.isna(score):
        return "unknown"
    return "stable" if score <= base["max"] else ("moderate" if score <= base["max"] * MAJOR_FACTOR else "major")


def reference_year(G: pd.DataFrame, end, years_back: int = 1) -> pd.DataFrame:
    """Open days of the 365 days up to the end of the reference window (the same day `years_back` years before `end`): the usual level of the series."""
    U = usable_rows(G)
    e = pd.Timestamp(end) - pd.DateOffset(years=years_back)
    return U[(U["target_date"] > e - pd.Timedelta(days=365)) & (U["target_date"] <= e)]


def check(G: pd.DataFrame, cols: list[str], start, end, years_back: int = 1, bins: int = 5, baseline: dict | None = None) -> dict:
    """Full drift check of one series for the window [start, end]: feature table, target drift, verdict.
    With a baseline (calibrate) the verdict is the calibrated one and `ratio` is the shift as a multiple of the normal shift;
    the verdict of the fixed per-feature rule stays in summary['raw_status']."""
    ref, cur = windows(G, start, end, years_back)
    mon = monitored_columns(cols)
    ry = reference_year(G, end, years_back)
    ry = ry if len(ry) >= MIN_ROWS else None
    t = feature_drift(ref, cur, mon, bins, scale_ref=ry)
    tg = target_drift(ref, cur, scale_ref=ry)
    sm = summarize(t, tg)
    sm["raw_status"] = sm["status"]
    if baseline is not None:
        sm["status"] = calibrated_status(sm["median_size"], baseline)
        sm["ratio"] = sm["median_size"] / baseline["median"] if baseline["median"] > 0 else np.nan
        sm["normal_max"] = baseline["max"]
    return {"table": t, "target": tg, "summary": sm, "n_ref": len(ref), "n_cur": len(cur)}


def timeline(G: pd.DataFrame, cols: list[str], start, end, window_days: int = 90, step: str = "MS", years_back: int = 1,
             baseline: dict | None = None) -> pd.DataFrame:
    """Drift at the end of every month of [start, end]: the last `window_days` days up to that month end, each against the same days a year earlier.
    (Single calendar months have only about 30 open days: too few for a stable verdict.)"""
    rows = []
    off = pd.tseries.frequencies.to_offset(step)
    for a in pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq=step):
        e = min(a + off - pd.Timedelta(days=1), pd.Timestamp(end))
        res = check(G, cols, e - pd.Timedelta(days=window_days - 1), e, years_back)
        s = res["summary"]
        rows.append({"period": a, "window_end": e, "n_cur": res["n_cur"], "n_ref": res["n_ref"], "raw_status": s["status"],
                     "status": calibrated_status(s["median_size"], baseline) if baseline is not None else s["status"], "share_flagged": s["share_flagged"],
                     "median_size": s["median_size"], "max_size": s["max_size"], "target_size": s["target_size"],
                     "ratio": s["median_size"] / baseline["median"] if baseline is not None and baseline["median"] > 0 else np.nan,
                     "limit_ratio": s["median_size"] / baseline["max"] if baseline is not None and baseline["max"] > 0 else np.nan})
    return pd.DataFrame(rows)