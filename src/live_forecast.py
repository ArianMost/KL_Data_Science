"""Week 5, Part 1: live T+3 forecasts for the dashboard. The saved Week 4 models are loaded and predict on demand.

Reads the Part 1 folder (data/processed/week4/):
  features.parquet          one row per origin day and series (index origin_date); the inputs of every model
  selected_features.json    settings of Part 1 (test period, horizon)
  baseline_test.parquet     chosen baseline per series for the test year (comparison, and fallback for a new store)
  models/<store>_<Article>.joblib          local model of one series (notebook 10)
  models/<store>_<Article>_pooled.joblib   pooled relative model of the new store 2250 (notebook 10)

The models were trained on target days up to 28.02.2025, so only the test year (from 01.03.2025) is out-of-sample. The dashboard
therefore offers only dates from the test year; earlier days would be training data and flatter the model.
Assumption (as in Week 4): promotions and prices valid on the target day t+3 are known on the origin day t."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src import local_cold_start as CS
from src import local_export as EX
from src import local_models as LM
from src import local_selection as LS

BASELINE_FILE = "baseline_test.parquet"
COLD_START_PHASE_DAYS = 28


def load_inputs(directory: str | Path) -> tuple[pd.DataFrame, dict, pd.DataFrame | None] | None:
    """(features, meta, baselines or None); None if the Part 1 files are missing. Store ids are text."""
    d = Path(directory)
    if not (d / "features.parquet").exists() or not (d / "selected_features.json").exists():
        return None
    feats, _, meta, _ = LS.load_part1(d)
    feats = feats.assign(store=feats["store"].astype(str))
    base = None
    if (d / BASELINE_FILE).exists():
        base = pd.read_parquet(d / BASELINE_FILE)
        base["store"] = base["store"].astype(str)
        base["target_date"] = pd.to_datetime(base["target_date"])
    return feats, meta, base


def model_path(directory: str | Path, store: str, article: str) -> Path | None:
    """The saved model of a series; a store without its own model file but with a pooled one is the new store."""
    m = Path(directory) / "models"
    stem = f"{store}_{article.split()[0]}"
    for name in (f"{stem}.joblib", f"{stem}_pooled.joblib"):
        if (m / name).exists():
            return m / name
    return None


def available_series(directory: str | Path, feats: pd.DataFrame) -> dict[str, list[str]]:
    """{article: [stores]} for every series that has both features and a saved model."""
    out: dict[str, list[str]] = {}
    for (st, art), _ in feats.groupby(["store", "article"], sort=True):
        if model_path(directory, st, art) is not None:
            out.setdefault(art, []).append(st)
    return {a: sorted(s, key=lambda x: (len(x), x)) for a, s in out.items()}


def is_pooled(path: Path) -> bool:
    return path.stem.endswith("_pooled")


def describe_fit(fit: dict, path: Path) -> dict:
    return {"file": path.name, "kind": "pooled relative model (new store)" if is_pooled(path) else
            ("blend" if fit.get("kind") == "blend" else f"{fit.get('kind')} model"),
            "n_features": len(fit["cols"]), "train_rows": int(fit["n_train"]), "train_end": pd.Timestamp(fit["train_end"]).date()}


def live_table(fit: dict, pooled: bool, G: pd.DataFrame, start, end, baseline: pd.DataFrame | None = None) -> pd.DataFrame:
    """Predict the target days in [start, end] of one series now, and return them in the layout of the saved Week 4 table
    (local_export.COLUMNS) so that the dashboard scores and exports them the same way."""
    store, article = str(G["store"].iloc[0]), G["article"].iloc[0]
    bmap = pd.Series(dtype=float)
    if baseline is not None:
        b = baseline[(baseline["store"] == store) & (baseline["article"] == article)]
        bmap = b.drop_duplicates("target_date").set_index("target_date")["baseline"]
    base_on_G = G["target_date"].map(bmap)                      # keeps the index of G, so it can serve as the fallback of the pooled model
    if pooled:
        P = CS.predict_pooled(fit, G, start, end, fallback=base_on_G)
        age = (P["target_date"] - G.index.min()).dt.days
    else:
        P = LM.predict_series(fit, G, start, end)
        age = pd.Series(np.nan, index=P.index)
    P = P.assign(baseline=P["target_date"].map(bmap).to_numpy(), age_days=age.to_numpy())
    label = "pooled relative model (new store)" if pooled else f"local: {fit.get('name', 'model')}"
    out = EX.prediction_table(G, P, start, end, lambda s, a: label)
    out["target_date"] = pd.to_datetime(out["target_date"])
    out["origin_date"] = pd.to_datetime(out["origin_date"])
    return out


def agreement(live: pd.DataFrame, saved: pd.DataFrame | None) -> float | None:
    """Largest absolute difference between the live forecast and the forecast saved by notebook 10 on the same days (None if not comparable).
    It should be ~0: the same model on the same features."""
    if saved is None or live.empty:
        return None
    s = saved[(saved["store"] == live["store"].iloc[0]) & (saved["article"] == live["article"].iloc[0])]
    m = live.merge(s[["target_date", "forecast"]], on="target_date", suffixes=("", "_saved"))
    return float((m["forecast"] - m["forecast_saved"]).abs().max()) if len(m) else None