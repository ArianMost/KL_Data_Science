"""Bonus step 3: repair the decayed models and show that the repair helps.

Candidates (all causal: a forecast made on origin day t uses only target days <= t):
  unadjusted             the saved Week 4 models, as they are (the reference)
  recalibrate N d        forecast x factor, factor = actual / forecast of the last N days (clipped to 0.5 .. 2)
  retrain every E d      refit on all history known so far (Part 3 recommendation: expanding window), every E days
  retrain + recalibrate  both
The choice is made on the first 91 days of the crisis year only; the rest of the year scores it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LO, HI = 0.5, 2.0
TOL, MAX_BIAS = 0.005, 0.10


# ----------------------------------------------------------------------------- scoring helpers
def pooled(t: pd.DataFrame, col: str = "forecast") -> pd.Series:
    """WMAPE and BIAS on open days, errors and sales summed first (as in Weeks 4 and 5)."""
    o = t[t["status"] == "open"]
    a, f = o["actual"].to_numpy(float), o[col].to_numpy(float)
    return pd.Series({"WMAPE": np.abs(a - f).sum() / max(a.sum(), 1e-9), "BIAS": (f - a).sum() / max((f + a).sum(), 1e-9), "days": float(len(o))})


def window(t: pd.DataFrame, start, end) -> pd.DataFrame:
    return t[(t["target_date"] >= pd.Timestamp(start)) & (t["target_date"] <= pd.Timestamp(end))]


# ----------------------------------------------------------------------------- recalibration
def recalibrate(t: pd.DataFrame, n: int, lo: float = LO, hi: float = HI, min_days: int | None = None, shrink: float = 1.0) -> pd.DataFrame:
    """Scale each open-day forecast by actual / forecast over the open target days in (origin - n, origin] of the same series.
    Only target days up to the origin day are used: they are known when the forecast is made. Fewer than `min_days` (default n / 4)
    open days in the window, or no forecast mass: factor 1. shrink < 1 moves the factor only that share of the way from 1 (damping)."""
    min_days = max(int(n / 4), 1) if min_days is None else min_days
    parts = []
    for _, g in t.groupby(["store", "article"], sort=False):
        g = g.sort_values("target_date").copy()
        o = g[g["status"] == "open"]
        cal = pd.date_range(g["target_date"].min() - pd.Timedelta(days=1), g["target_date"].max())
        cum = lambda s: s.reindex(cal).fillna(0.0).cumsum().to_numpy()      # noqa: E731
        ca, cf = cum(o.groupby("target_date")["actual"].sum()), cum(o.groupby("target_date")["forecast"].sum())
        cn = cum(o.groupby("target_date").size().astype(float))

        def at(c, day):                                                      # cumulative value up to and including `day`
            i = np.clip(((day - cal[0]).dt.days).to_numpy(), -1, len(cal) - 1)
            return np.where(i < 0, 0.0, c[np.clip(i, 0, None)])
        hi_d = g["origin_date"]; lo_d = hi_d - pd.Timedelta(days=n)
        a, f, k = at(ca, hi_d) - at(ca, lo_d), at(cf, hi_d) - at(cf, lo_d), at(cn, hi_d) - at(cn, lo_d)
        fac = np.where((f > 1e-9) & (k >= min_days), np.clip(a / np.where(f > 1e-9, f, 1.0), lo, hi), 1.0)
        fac = 1.0 + shrink * (fac - 1.0)
        g["factor"] = fac
        g["forecast"] = np.where(g["status"] == "open", g["forecast"] * fac, g["forecast"])
        parts.append(g)
    return pd.concat(parts).sort_values(["store", "article", "target_date"]).reset_index(drop=True)


# ----------------------------------------------------------------------------- retraining
def retrain_name(every: int, half_life: float | None = None) -> str:
    return f"retrain every {every} d" + ("" if half_life is None else f", recent data weighted (half-life {int(half_life)} d)")


def retrained_table(G: pd.DataFrame, cols: list[str], start, end, every: int, half_life: float | None = None):
    """Expanding-window refit every `every` days (src/backtesting.py), returned in the Week 4 export layout.
    half_life: optional recency weights (a training day counts half as much every `half_life` days further back)."""
    from src import backtesting as BT
    from src import local_export as EX
    out, cost = BT.backtest(G, cols, start, end, every, None, half_life_days=half_life)
    P = out.assign(baseline=np.nan, age_days=np.nan)
    return EX.prediction_table(G, P, start, end, lambda s, a: retrain_name(every, half_life)), cost


# ----------------------------------------------------------------------------- choice and proof
def evaluate(tabs: dict[str, pd.DataFrame], start, end, fits: dict[str, float]) -> pd.DataFrame:
    rows = {k: pooled(window(v, start, end)) for k, v in tabs.items()}
    out = pd.DataFrame(rows).T
    out["fits_per_year"] = pd.Series(fits)
    return out


def choose(sel: pd.DataFrame, reference: str = "unadjusted", tol: float = TOL, max_bias: float = MAX_BIAS) -> tuple[str, str]:
    """Rule fixed before the test window: among candidates with |BIAS| <= max_bias on the selection window, those within `tol` of the best
    WMAPE; the cheapest of them (fewest refits per year, then the simplest name order). No candidate inside the bias limit: the lowest
    |BIAS|. Returns (name, how it was chosen)."""
    c = sel.drop(index=reference)
    ok = c[c["BIAS"].abs() <= max_bias]
    if ok.empty:
        return c["BIAS"].abs().idxmin(), "no candidate within the bias limit: lowest |BIAS|"
    close = ok[ok["WMAPE"] <= ok["WMAPE"].min() + tol]
    return close.sort_values(["fits_per_year", "WMAPE"]).index[0], f"{len(close)} within {tol:.1%} of the best WMAPE inside the bias limit: cheapest"


def paired_bootstrap(u: pd.DataFrame, m: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    """Weeks resampled with replacement (all series of a week together): pooled WMAPE and |BIAS| of the unadjusted model minus the repair.
    Positive = the repair is better."""
    key = ["store", "article", "target_date"]
    x = u[u["status"] == "open"][key + ["actual", "forecast"]].merge(m[m["status"] == "open"][key + ["forecast"]], on=key, suffixes=("_u", "_m"))
    x["week"] = x["target_date"].dt.to_period("W")
    g = x.assign(eu=(x["actual"] - x["forecast_u"]).abs(), em=(x["actual"] - x["forecast_m"]).abs()).groupby("week")[
        ["eu", "em", "actual", "forecast_u", "forecast_m"]].sum()
    rng = np.random.default_rng(seed)
    w = g.to_numpy()
    d_w, d_b = [], []
    for _ in range(n_boot):
        s = w[rng.integers(0, len(w), len(w))].sum(axis=0)
        eu, em, y, fu, fm = s
        d_w.append((eu - em) / y)
        d_b.append(abs((fu - y) / (fu + y)) - abs((fm - y) / (fm + y)))
    q = lambda v: tuple(np.percentile(v, [2.5, 97.5]))                      # noqa: E731
    return {"weeks": len(g), "wmape_gain_ci": q(d_w), "bias_gain_ci": q(d_b), "share_wmape_better": float(np.mean(np.array(d_w) > 0)),
            "share_bias_better": float(np.mean(np.array(d_b) > 0))}


def per_series(u: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for k, g in u[u["status"] == "open"].groupby(["store", "article"]):
        mm = m[(m["store"] == k[0]) & (m["article"] == k[1])]
        pu, pm = pooled(g), pooled(mm)
        rows[k] = {"WMAPE_unadjusted": pu["WMAPE"], "WMAPE_repair": pm["WMAPE"], "BIAS_unadjusted": pu["BIAS"], "BIAS_repair": pm["BIAS"]}
    out = pd.DataFrame(rows).T
    out["WMAPE_better"] = out["WMAPE_repair"] < out["WMAPE_unadjusted"]
    out["absBIAS_better"] = out["BIAS_repair"].abs() < out["BIAS_unadjusted"].abs()
    return out


# ----------------------------------------------------------------------------- the candidate set
DAMPED = dict(n=56, shrink=0.5, lo=0.8, hi=1.25)           # round 2: half of the correction, window 56 days, factor limited to 0.8 .. 1.25


def build_candidates(F: pd.DataFrame, cols: list[str], U: pd.DataFrame, warm, end, cache_dir=None, reuse: bool = False,
                     retrain_fn=None, log=print):
    """All candidate forecast tables. U = the unadjusted forecasts from `warm` (history for the recalibration) to `end`.
    Round 1 was fixed before its scoring window was looked at; round 2 was added afterwards, so its gain is exploratory.
    reuse + cache_dir: tables saved by an earlier run are loaded and only missing candidates are trained.
    Returns (tables, refits per year, names of round 1, names of round 2)."""
    from pathlib import Path
    retrain_fn = retrain_fn or retrained_table
    tabs, fits = {"unadjusted": U}, {"unadjusted": 0.0}
    if reuse and cache_dir is not None:
        cp, cf = Path(cache_dir) / "crisis_mitigation_predictions.parquet", Path(cache_dir) / "crisis_mitigation_selection.csv"
        if cp.exists() and cf.exists():
            for k, t in pd.read_parquet(cp).groupby("candidate"):
                tabs[k] = t.drop(columns="candidate").reset_index(drop=True)
            fits.update(pd.read_csv(cf, index_col=0)["fits_per_year"].to_dict())
            log(f"reusing {len(tabs) - 1} candidates from the earlier run")
    for n in (14, 28, 56):
        k = f"recalibrate {n} d"
        if k not in tabs:
            tabs[k], fits[k] = recalibrate(U, n), 0.0

    def retrain(every, hl=None):
        k = retrain_name(every, hl)
        if k in tabs:
            return k
        parts, f_year = [], []
        for (st, art), G in F.groupby(["store", "article"], sort=True):
            T, cost = retrain_fn(G, cols, warm, end, every, hl)
            parts.append(T); f_year.append(cost["fits_per_year"])
            log(f"  {k}: {st} {art} ({cost['n_fits']} fits, {cost['seconds']:.0f} s)")
        tabs[k], fits[k] = pd.concat(parts, ignore_index=True), float(pd.Series(f_year).mean())
        return k

    def recal(base, label=None, **kw):
        k = label or f"{base} + recalibrate 28 d"
        if k not in tabs:
            tabs[k], fits[k] = recalibrate(tabs[base], kw.get("n", 28), lo=kw.get("lo", LO), hi=kw.get("hi", HI), shrink=kw.get("shrink", 1.0)), fits[base]
        return k

    r30, r7 = retrain(30), retrain(7)
    recal(r30); recal(r7)
    h90, h180 = retrain(7, 90), retrain(7, 180)
    for b in (r7, h90, h180):
        recal(b, label=f"{b} + damped recalibration (56 d, half the correction)", **DAMPED)
    # the rounds are named, not inferred: tables loaded from an earlier run may already hold round 2
    round1 = ["unadjusted", "recalibrate 14 d", "recalibrate 28 d", "recalibrate 56 d", r30, f"{r30} + recalibrate 28 d", r7, f"{r7} + recalibrate 28 d"]
    return tabs, fits, round1, [k for k in tabs if k not in round1]