"""Bonus step 2: how far did the inputs move in the crisis year, and how much did the unchanged Week 4 models decay?

    python -m src.crisis_decay        (or: make crisis-decay)

Reads the original and the crisis consolidated tables and the saved Week 4 models; writes only to data/crisis/processed/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src import crisis as C
from src import drift as DR
from src import local_selection as LS


def finding(t: str) -> None:
    print("Finding:", t)


def drift_crisis(F: pd.DataFrame, all_cols: list[str], val: tuple, crisis: tuple) -> pd.DataFrame:
    """Calibrated drift timeline of the crisis year for every series (calibration = the validation year, as in Part 2)."""
    parts = []
    for (st, art), G in F.groupby(["store", "article"], sort=True):
        base = DR.calibrate(G, all_cols, *val)
        if base is None:
            continue
        tl = DR.timeline(G, all_cols, *crisis, baseline=base).assign(store=st, article=art)
        parts.append(tl)
    out = pd.concat(parts, ignore_index=True)
    out["series"] = out["store"] + " " + out["article"].str.split().str[0]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", default="data/processed/consolidated.parquet")
    ap.add_argument("--new", default="data/crisis/processed/consolidated.parquet")
    ap.add_argument("--part1", default="data/processed/week4")
    ap.add_argument("--out", default="data/crisis/processed")
    ap.add_argument("--crisis-start", default="2026-03-01")
    ap.add_argument("--crisis-end", default="2027-02-28")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    saved, SEL, META, CAND = LS.load_part1(a.part1)
    saved["store"] = saved["store"].astype(str)
    all_cols = [c for c in CAND if c != "target_date"]
    d = C.combine(pd.read_parquet(a.old), pd.read_parquet(a.new))
    series = C.series_in_both(d, a.crisis_start)
    finding(f"{len(series)} series have rows before and in the crisis year; the others cannot be scored: "
            f"{[k for k in saved.groupby(['store', 'article']).groups if k not in series]}")
    F = C.align_store_codes(C.build_features(d, series, a.crisis_end), saved)
    keep = saved[[(s, r) in set(series) for s, r in zip(saved['store'], saved['article'])]]
    allr = C.reproduces_week4(F, keep, [c for c in all_cols if c in F.columns])
    rep = C.reproduces_week4(F, keep, [c for c in all_cols if c in F.columns], until=META["test_end"])
    finding(f"features rebuilt on the combined data vs the saved Week 4 features, target days up to {META['test_end']}: {rep['rows_compared']:,} rows, "
            f"{rep['columns']} columns, {rep['rows_differing']} rows differ, largest difference {rep['max_abs_diff']:.2g} (must be 0).")
    finding(f"including the last origin days of the original data: {allr['rows_differing']} rows differ, columns {allr['differing_columns']}, "
            f"origin days {allr['origin_first']} to {allr['origin_last']} (expected: only the last 3 days before 2026-02-28, whose target was unknown in Week 4).")
    F.to_parquet(out / "crisis_features.parquet")

    # 1) decay of the unchanged models
    T = C.score_models(F, a.part1, META["test_start"], META["test_end"])
    X = C.score_models(F, a.part1, a.crisis_start, a.crisis_end)
    X.to_parquet(out / "crisis_predictions_unadjusted.parquet", index=False)
    pt, px = C.pooled(T), C.pooled(X)
    finding(f"pooled over the {len(series)} series, unchanged Week 4 models: test year WMAPE {pt['WMAPE']:.1%}, BIAS {pt['BIAS']:+.1%} | "
            f"crisis year WMAPE {px['WMAPE']:.1%}, BIAS {px['BIAS']:+.1%} (decay {px['WMAPE'] - pt['WMAPE']:+.1%} points WMAPE).")
    art_t, art_x = C.summary(T, "article"), C.summary(X, "article")
    for art in art_x.index:
        finding(f"{art}: WMAPE {art_t.loc[art, 'WMAPE']:.1%} -> {art_x.loc[art, 'WMAPE']:.1%}, BIAS {art_t.loc[art, 'BIAS']:+.1%} -> {art_x.loc[art, 'BIAS']:+.1%}")
    mo = C.monthly(X)
    finding("crisis year by month (WMAPE / BIAS): " + "; ".join(f"{p.strftime('%b %y')} {r.WMAPE:.0%} / {r.BIAS:+.0%}" for p, r in mo.iterrows()))
    per = C.summary(X, ["store", "article"]).assign(WMAPE_test=C.summary(T, ["store", "article"])["WMAPE"], BIAS_test=C.summary(T, ["store", "article"])["BIAS"])
    finding(f"series with |BIAS| above 10% in the crisis year: {int((per['BIAS'].abs() > 0.10).sum())} of {len(per)} (test year: {int((per['BIAS_test'].abs() > 0.10).sum())})")
    per.round(3).to_csv(out / "crisis_decay_by_series.csv")

    # 2) drift on the crisis year, calibrated as in Part 2
    val = (META["val_start"], (pd.Timestamp(META["test_start"]) - pd.Timedelta(days=1)).date())
    TL = drift_crisis(F, all_cols, val, (a.crisis_start, a.crisis_end))
    TL.to_csv(out / "crisis_drift_timeline.csv", index=False)
    finding(f"calibrated drift verdicts over {int(TL['status'].ne('unknown').sum())} series-months: {TL['status'].value_counts().to_dict()}")
    finding("median multiple of the normal range by month end: " + str({k.strftime('%b %y'): round(v, 2) for k, v in TL.groupby('window_end')['limit_ratio'].median().items()}))
    g = TL.assign(a=TL["article"].str.split().str[0]).groupby("a")["limit_ratio"].agg(["median", "max"]).round(2)
    finding(f"multiple of the normal range per article (median, max): {g.to_dict('index')}")
    finding(f"share of series-months above normal: {(TL['status'].isin(['moderate', 'major'])).mean():.0%}; far above normal: {(TL['status'] == 'major').mean():.0%}")
    print(f"\nwrote crisis_features.parquet, crisis_predictions_unadjusted.parquet, crisis_decay_by_series.csv, crisis_drift_timeline.csv to {out}")


if __name__ == "__main__":
    main()