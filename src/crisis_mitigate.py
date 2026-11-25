"""Bonus step 3 (runner): choose a repair on the first 91 days of the crisis year, then score it on the rest.

    python -m src.crisis_mitigate        (or: make crisis-mitigate)

Reads data/crisis/processed/crisis_features.parquet (written by crisis_decay) and the saved Week 4 models. Writes to data/crisis/processed/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src import crisis as C
from src import crisis_mitigation as M
from src import local_selection as LS


def finding(t: str) -> None:
    print("Finding:", t)


def fmt(df: pd.DataFrame) -> str:
    return "; ".join(f"{k}: {r.WMAPE:.1%} / {r.BIAS:+.1%}" for k, r in df.iterrows())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part1", default="data/processed/week4")
    ap.add_argument("--crisis", default="data/crisis/processed")
    ap.add_argument("--crisis-start", default="2026-03-01")
    ap.add_argument("--crisis-end", default="2027-02-28")
    ap.add_argument("--sel-days", type=int, default=91, help="length of the selection window at the start of the crisis year")
    ap.add_argument("--reuse", action="store_true", help="reuse the candidate tables of an earlier run, only train the new ones")
    ap.add_argument("--warm-days", type=int, default=56, help="history before the crisis year that recalibration may look at")
    a = ap.parse_args()
    out = Path(a.crisis)

    _, _, META, CAND = LS.load_part1(a.part1)
    cols = [c for c in CAND if c != "target_date"]
    F = pd.read_parquet(out / "crisis_features.parquet")
    F["store"] = F["store"].astype(str)
    start = pd.Timestamp(a.crisis_start)
    warm = start - pd.Timedelta(days=a.warm_days)
    sel_end = start + pd.Timedelta(days=a.sel_days - 1)
    test_start = sel_end + pd.Timedelta(days=1)
    finding(f"selection window {start.date()} to {sel_end.date()}; scoring window {test_start.date()} to {a.crisis_end}; {F.groupby(['store', 'article']).ngroups} series.")

    U = C.score_models(F, a.part1, warm, a.crisis_end)
    tabs, fits, round1, round2 = M.build_candidates(F, cols, U, warm, a.crisis_end, cache_dir=out, reuse=a.reuse, log=lambda t: print(t, flush=True))

    sel = M.evaluate(tabs, start, sel_end, fits)
    finding("selection window, WMAPE / BIAS: " + fmt(sel) + f"   [round 2, added after seeing round 1 results: {round2}]")
    test = M.evaluate(tabs, test_start, a.crisis_end, fits)
    finding("scoring window, every candidate, WMAPE / BIAS: " + fmt(test))
    for label, names in (("ROUND 1 (rule fixed before scoring)", round1), ("ROUND 2 (exploratory, all candidates)", list(tabs))):
        pick, how = M.choose(sel.loc[names])
        u, m = M.window(tabs["unadjusted"], test_start, a.crisis_end), M.window(tabs[pick], test_start, a.crisis_end)
        pu, pm = M.pooled(u), M.pooled(m)
        finding(f"{label}: chosen on the selection window: {pick} ({how}); refits per year {fits[pick]:.0f}.")
        finding(f"  scoring window, unadjusted -> {pick}: WMAPE {pu['WMAPE']:.1%} -> {pm['WMAPE']:.1%} ({pu['WMAPE'] - pm['WMAPE']:+.1%} points), BIAS {pu['BIAS']:+.1%} -> {pm['BIAS']:+.1%}.")
        for art in sorted(u["article"].unique()):
            x, y = M.pooled(u[u["article"] == art]), M.pooled(m[m["article"] == art])
            finding(f"  {art}: WMAPE {x['WMAPE']:.1%} -> {y['WMAPE']:.1%}, BIAS {x['BIAS']:+.1%} -> {y['BIAS']:+.1%}")
        ps = M.per_series(u, m)
        finding(f"  series with a lower WMAPE: {int(ps['WMAPE_better'].sum())} of {len(ps)}; lower |BIAS|: {int(ps['absBIAS_better'].sum())} of {len(ps)}; "
                f"series with |BIAS| > 10%: {int((ps['BIAS_unadjusted'].abs() > 0.1).sum())} -> {int((ps['BIAS_repair'].abs() > 0.1).sum())}")
        bs = M.paired_bootstrap(u, m)
        finding(f"  weekly block bootstrap over {bs['weeks']} weeks, 95% interval of the gain: WMAPE {bs['wmape_gain_ci'][0]:+.1%} to {bs['wmape_gain_ci'][1]:+.1%} points, "
                f"|BIAS| {bs['bias_gain_ci'][0]:+.1%} to {bs['bias_gain_ci'][1]:+.1%}.")
        mu, mm = C.monthly(u), C.monthly(m)
        finding("  by month, WMAPE / BIAS unadjusted -> repair: " + "; ".join(f"{p.strftime('%b %y')} {mu.loc[p, 'WMAPE']:.0%}/{mu.loc[p, 'BIAS']:+.0%} -> {mm.loc[p, 'WMAPE']:.0%}/{mm.loc[p, 'BIAS']:+.0%}" for p in mu.index))
        if names is round1:
            ps.round(4).to_csv(out / "crisis_mitigation_by_series.csv")
    sel.round(4).to_csv(out / "crisis_mitigation_selection.csv"); test.round(4).to_csv(out / "crisis_mitigation_scoring.csv")
    pd.concat([t.assign(candidate=k) for k, t in tabs.items()], ignore_index=True).to_parquet(out / "crisis_mitigation_predictions.parquet", index=False)
    print(f"\nwrote crisis_mitigation_selection.csv, crisis_mitigation_scoring.csv, crisis_mitigation_by_series.csv, crisis_mitigation_predictions.parquet to {out}")


if __name__ == "__main__":
    main()