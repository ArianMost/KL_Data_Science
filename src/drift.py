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


def psi_and_test(ref, cur, bins: int = 5, eps: float = 1e-4) -> dict:
    """PSI, the p-value of the test and which test was used. NaN where a feature has fewer than MIN_ROWS values or is constant in the reference."""
    r, c = pd.Series(ref).dropna().to_numpy(float), pd.Series(cur).dropna().to_numpy(float)
    out = {"psi": np.nan, "p_value": np.nan, "test": "", "n_ref": len(r), "n_cur": len(c)}
    if len(r) < MIN_ROWS or len(c) < MIN_ROWS or np.unique(r).size < 2:
        return out
    vals = np.unique(r)
    if vals.size <= DISCRETE_MAX:                                    # flags and few distinct values: the values are the bins
        cats = np.union1d(vals, np.unique(c))
        pr = np.array([(r == v).mean() for v in cats]); pc = np.array([(c == v).mean() for v in cats])
        table = np.array([[(r == v).sum() for v in cats], [(c == v).sum() for v in cats]])
        table = table[:, table.sum(axis=0) > 0]
        p = stats.chi2_contingency(table)[1] if table.shape[1] > 1 else 1.0
        out["test"] = "chi-square"
    else:
        edges = np.unique(np.quantile(r, np.linspace(0, 1, bins + 1)[1:-1]))
        idx_r, idx_c = np.searchsorted(edges, r, side="right"), np.searchsorted(edges, c, side="right")
        k = len(edges) + 1
        pr = np.bincount(idx_r, minlength=k) / len(r); pc = np.bincount(idx_c, minlength=k) / len(c)
        p = stats.ks_2samp(r, c).pvalue
        out["test"] = "KS"
    pr, pc = np.clip(pr, eps, None), np.clip(pc, eps, None)
    out["psi"], out["p_value"] = float(((pc - pr) * np.log(pc / pr)).sum()), float(p)
    return out



def level(psi: float) -> str:
    return "n/a" if pd.isna(psi) else ("major" if psi >= PSI_MAJOR else ("moderate" if psi >= PSI_MODERATE else "stable"))


def feature_drift(ref: pd.DataFrame, cur: pd.DataFrame, cols: list[str], bins: int = 5, alpha: float = 0.01) -> pd.DataFrame:
    """One row per feature: PSI, p-value, whether it is flagged, level, means in both windows."""
    rows = []
    for c in cols:
        r = psi_and_test(ref[c], cur[c], bins)
        rows.append({"feature": c, "group": feature_group(c), **r, "mean_ref": pd.Series(ref[c]).mean(), "mean_cur": pd.Series(cur[c]).mean()})
    t = pd.DataFrame(rows)
    t["flagged"] = (t["psi"] >= PSI_MODERATE) & (t["p_value"] < alpha)
    t["level"] = [level(x) if f else ("n/a" if pd.isna(x) else "stable") for x, f in zip(t["psi"], t["flagged"])]
    return t.sort_values("psi", ascending=False, na_position="last").reset_index(drop=True)


def summarize(table: pd.DataFrame, target: dict | None = None) -> dict:
    """Dataset-level verdict. share = flagged features / testable features. Status: stable, moderate drift or major drift."""
    ok = table[table["psi"].notna()]
    share = float(ok["flagged"].mean()) if len(ok) else np.nan
    major = float((ok["level"] == "major").mean()) if len(ok) else np.nan
    status = "unknown" if pd.isna(share) else ("major" if share >= SHARE_MAJOR else ("moderate" if share >= SHARE_MODERATE else "stable"))
    return {"status": status, "share_flagged": share, "share_major": major, "n_features": len(ok),
            "median_psi": float(ok["psi"].median()) if len(ok) else np.nan, "max_psi": float(ok["psi"].max()) if len(ok) else np.nan,
            "by_group": ok.groupby("group")["flagged"].mean().to_dict(), "target_psi": (target or {}).get("psi", np.nan),
            "target_flagged": bool((target or {}).get("flagged", False))}


def target_drift(ref: pd.DataFrame, cur: pd.DataFrame, alpha: float = 0.01) -> dict:
    r = psi_and_test(ref["y"], cur["y"])
    r["flagged"] = bool(pd.notna(r["psi"]) and r["psi"] >= PSI_MODERATE and r["p_value"] < alpha)
    return r


def windows(G: pd.DataFrame, start, end, years_back: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(reference, current) rows of one series: open days whose target day is in [start, end], and the same calendar days years_back earlier."""
    U = usable_rows(G)
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    cur = U[(U["target_date"] >= s) & (U["target_date"] <= e)]
    off = pd.DateOffset(years=years_back)
    ref = U[(U["target_date"] >= s - off) & (U["target_date"] <= e - off)]
    return ref, cur