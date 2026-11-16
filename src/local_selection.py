"""Week 4, Step 7: feature selection for one store-article series, on the training period only.

1. Pre-filter: drop constant features and near-duplicates (|correlation| > 0.95).
2. Permutation importance on expanding-window validation folds: a feature is kept if shuffling it makes the
   WMAPE clearly worse in at least `min_folds` of the folds.
No row with a target day after `train_end` is ever used, so the test year cannot influence the choice."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

NOT_FEATURES = ("y", "target_date", "store", "article")
MIN_EFFECT = 0.001            # shuffling must cost at least 0.1 percentage points of WMAPE


def wmape(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.abs(y - p).sum() / max(np.abs(y).sum(), 1e-9))


def make_model(seed: int = 0) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
                                         l2_regularization=1.0, random_state=seed)


def usable_rows(X: pd.DataFrame, train_end: pd.Timestamp | None = None) -> pd.DataFrame:
    """Rows with a real target: not a closed day, not an article that is not offered, y known; optionally only target days up to train_end."""
    ok = X["y"].notna()
    for c in ("target_closed", "target_not_offered"):
        if c in X:
            ok &= X[c].fillna(0) == 0
    if train_end is not None:
        ok &= X["target_date"] <= pd.Timestamp(train_end)
    return X[ok]


def prefilter(X: pd.DataFrame, cols: list[str], corr_threshold: float = 0.95) -> tuple[list[str], dict[str, str]]:
    """Returns (kept columns, {dropped column: reason}). Of two near-duplicates the one listed first is kept."""
    dropped: dict[str, str] = {}
    live = []
    for c in cols:
        if X[c].nunique(dropna=True) <= 1:
            dropped[c] = "constant (or empty) in the training period"
        else:
            live.append(c)
    corr = X[live].corr(method="spearman").abs()
    kept: list[str] = []
    for c in live:
        twin = next((k for k in kept if corr.loc[c, k] > corr_threshold), None)
        if twin is None:
            kept.append(c)
        else:
            dropped[c] = f"near-duplicate of {twin} (|rho| = {corr.loc[c, twin]:.2f})"
    return kept, dropped


def make_folds(X: pd.DataFrame, h: int = 3, n_folds: int = 3, span_days: int = 91) -> list[tuple[pd.Index, pd.Index]]:
    """Expanding windows ending at the last target day: the validation blocks are the last n_folds * span_days days.
    Training rows of a fold have target days that end h days before its first origin day, so nothing overlaps."""
    end = X["target_date"].max()
    folds = []
    for k in range(n_folds, 0, -1):
        v_start = end - pd.Timedelta(days=k * span_days - 1)
        v_end = v_start + pd.Timedelta(days=span_days - 1)
        val = X.index[(X["target_date"] >= v_start) & (X["target_date"] <= v_end)]
        tr = X.index[X["target_date"] < v_start - pd.Timedelta(days=h)]
        folds.append((tr, val))
    return folds


def select_features(X: pd.DataFrame, cols: list[str], train_end, h: int = 3, n_folds: int = 3, span_days: int = 91,
                    min_folds: int = 2, repeats: int = 5, seed: int = 0, min_train_rows: int = 200) -> tuple[list[str], pd.DataFrame]:
    """Returns (kept features, table with one row per candidate: status, reason, folds_helped, mean_importance)."""
    T = usable_rows(X, train_end)
    pre_kept, pre_dropped = prefilter(T, cols)
    rows = [{"feature": c, "status": "dropped", "reason": r, "folds_helped": np.nan, "mean_importance": np.nan} for c, r in pre_dropped.items()]
    helped = pd.Series(0, index=pre_kept, dtype=int)
    imp_all = pd.DataFrame(index=pre_kept)
    n_used = 0
    for i, (tr, val) in enumerate(make_folds(T, h, n_folds, span_days)):
        if len(tr) < min_train_rows or len(val) < 20:
            continue
        n_used += 1
        m = make_model(seed).fit(T.loc[tr, pre_kept], T.loc[tr, "y"])
        r = permutation_importance(m, T.loc[val, pre_kept], T.loc[val, "y"], n_repeats=repeats, random_state=seed,
                                   scoring=lambda est, Xv, yv: -wmape(yv, est.predict(Xv)))
        mean, std = pd.Series(r.importances_mean, pre_kept), pd.Series(r.importances_std, pre_kept)
        helped += ((mean > MIN_EFFECT) & (mean > std)).astype(int)
        imp_all[f"fold{i + 1}"] = mean
    if n_used == 0:
        raise ValueError("not enough training rows for a validation fold; inherit the features from similar series")
    need = min(min_folds, n_used)
    for c in pre_kept:
        ok = helped[c] >= need
        rows.append({"feature": c, "status": "kept" if ok else "dropped",
                     "reason": f"shuffling it hurt WMAPE in {helped[c]} of {n_used} folds" + ("" if ok else f" (need {need})"),
                     "folds_helped": int(helped[c]), "mean_importance": float(imp_all.mean(axis=1)[c])})
    table = pd.DataFrame(rows).set_index("feature").loc[list(cols)]
    return [c for c in cols if table.loc[c, "status"] == "kept"], table


def select_all(feats: pd.DataFrame, cols: list[str], train_end, h: int = 3, min_train_rows: int = 200, inherit_share: float = 0.5, **kw):
    """Select per store-article series. A series without enough training history (a new store such as 2250) inherits the
    features that were kept in at least `inherit_share` of the other stores for the same article, minus its all-missing features.
    Returns (selected {(store, article): [features]}, tables {(store, article): table}, inherited {(store, article): bool})."""
    selected, tables, inherited = {}, {}, {}
    todo = []
    for key, g in feats.groupby(["store", "article"], sort=True):
        if len(usable_rows(g, train_end)) < min_train_rows + 91:
            todo.append(key)
            continue
        selected[key], tables[key] = select_features(g, cols, train_end, h, min_train_rows=min_train_rows, **kw)
        inherited[key] = False
    for store, art in todo:
        peers = [k for k in selected if k[1] == art]
        if not peers:
            raise ValueError(f"no peer series with enough history for article {art}")
        share = pd.Series({c: np.mean([c in selected[k] for k in peers]) for c in cols})
        g = feats[(feats["store"] == store) & (feats["article"] == art)]
        keep = [c for c in cols if share[c] >= inherit_share and g[c].notna().any() and g[c].nunique(dropna=True) > 1]
        selected[(store, art)] = keep
        t = pd.DataFrame({"status": ["kept" if c in keep else "dropped" for c in cols],
                          "reason": [f"inherited: kept in {share[c]:.0%} of the other {art} series" for c in cols],
                          "folds_helped": np.nan, "mean_importance": np.nan}, index=pd.Index(cols, name="feature"))
        tables[(store, art)], inherited[(store, art)] = t, True
    order = sorted(selected)
    return {k: selected[k] for k in order}, {k: tables[k] for k in order}, {k: inherited[k] for k in order}


GROUPS_HINT = ("lag_", "roll_", "wkday_", "year_win")


def feature_report(cols: list[str], selected: dict, tables: dict, inherited: dict) -> pd.DataFrame:
    """One row per candidate: in how many series it was kept, and the most common reason where it was dropped."""
    keys = list(selected)
    rows = []
    for c in cols:
        kept_in = sum(c in selected[k] for k in keys)
        reasons = pd.Series([tables[k].loc[c, "reason"] for k in keys if c not in selected[k] and not inherited[k]])
        short = reasons.map(lambda r: "constant in the training period" if r.startswith("constant")
                            else "tested: did not help in at least 2 of 3 folds" if r.startswith("shuffling")
                            else r.split(" (")[0])
        reason = "" if short.empty else short.value_counts().index[0]
        rows.append({"feature": c, "kept_in_series": kept_in, "of": len(keys), "main_reason_when_dropped": reason})
    return pd.DataFrame(rows).set_index("feature").sort_values("kept_in_series", ascending=False)


def save_part1(out_dir, feats, cols, selected, tables, inherited, meta: dict) -> dict:
    """Writes what Parts 2 to 4 read: features.parquet, selected_features.json (+ meta), feature_report.csv."""
    import json
    from pathlib import Path
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    f = feats.reset_index().rename(columns={feats.index.name or "index": "origin_date"})
    f.to_parquet(out / "features.parquet", index=False)
    sel = {f"{s}|{a}": {"features": v, "inherited": bool(inherited[(s, a)])} for (s, a), v in selected.items()}
    (out / "selected_features.json").write_text(json.dumps({"meta": meta, "candidates": cols, "selected": sel}, indent=2, default=str))
    rep = feature_report(cols, selected, tables, inherited)
    rep.to_csv(out / "feature_report.csv")
    return {"features": out / "features.parquet", "selected": out / "selected_features.json", "report": out / "feature_report.csv"}


def load_part1(out_dir):
    import json
    from pathlib import Path
    out = Path(out_dir)
    f = pd.read_parquet(out / "features.parquet")
    f["origin_date"] = pd.to_datetime(f["origin_date"])
    f = f.set_index("origin_date")
    j = json.loads((out / "selected_features.json").read_text())
    return f, {tuple(k.split("|")): v["features"] for k, v in j["selected"].items()}, j["meta"], j["candidates"]