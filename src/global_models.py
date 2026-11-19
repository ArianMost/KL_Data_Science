"""one global model for several stores and articles instead of one model per series.

Two ways to make the series comparable in one model:
  raw       the features keep their units; store_code, article_code and cluster_code (a Week 2 K-Means article cluster) are
            categorical features, so the trees can tell the series apart. Poisson loss with a log link makes the id effects multiplicative.
  relative  as in the cold-start model of Part 2: level features are divided by the recent level of their own series and the
            target is the ratio to that level. No ids; it can forecast a series that was never in the training data.
Everything is trained once on target days known before the period (same rule as the local models) and then forecasts the period."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import local_cold_start as CS
from src.local_models import make_estimator
from src.local_selection import usable_rows
from sklearn.ensemble import HistGradientBoostingRegressor

ID_COLS = ("store_code", "article_code")
CLUSTER_COL = "cluster_code"


def article_clusters(clusters: pd.DataFrame, articles, algo: str = "KMEANS") -> tuple[dict[str, int], list[str]]:
    """{article name: cluster} for the articles we forecast, and the names that were not found in the Week 2 table (matched ignoring case)."""
    key = {str(n).strip().casefold(): int(c) for n, c in zip(clusters["ARTICLE_NAME"], clusters[algo])}
    found, missing = {}, []
    for a in sorted(set(articles)):
        k = str(a).strip().casefold()
        if k in key:
            found[a] = key[k]
        else:
            missing.append(a)
    return found, missing


def add_cluster(G: pd.DataFrame, mapping: dict[str, int]) -> pd.DataFrame:
    return G.assign(**{CLUSTER_COL: G["article"].map(mapping).astype(float)})


def make_global_estimator(cols: list[str], seed: int = 0) -> HistGradientBoostingRegressor:
    """Same boosting settings as the local models (so the comparison is about pooling, not tuning), ids as categorical features."""
    base = make_estimator("hgb", "poisson", seed)
    cat = np.array([c in ID_COLS or c == CLUSTER_COL for c in cols])
    base.set_params(categorical_features=cat if cat.any() else None)
    return base


def _train_frame(G: pd.DataFrame, start, h: int, exclude_stores) -> pd.DataFrame:
    T = usable_rows(G, pd.Timestamp(start) - pd.Timedelta(days=h))
    return T[~T["store"].isin([str(s) for s in exclude_stores])]


def fit_global(G: pd.DataFrame, cols: list[str], start, h: int = 3, relative: bool = False, exclude_stores=(), seed: int = 0) -> dict:
    """Train one model on every series in G. exclude_stores: series that must not be in the training data (a store without history)."""
    T = _train_frame(G, start, h, exclude_stores)
    if relative:
        cols = [c for c in CS.relative_columns(cols) if c != CLUSTER_COL]
        X, L = CS.relative_design(T, cols)
        ok = L.notna()
        if ok.sum() < 200:
            raise ValueError("not enough rows to train")
        y = (T.loc[ok, "y"] / L[ok]).clip(lower=0)
        m = make_estimator("hgb", "poisson", seed).fit(X[ok], y)
        n = int(ok.sum())
    else:
        if len(T) < 200:
            raise ValueError("not enough rows to train")
        X = T[cols].astype(float)
        m = make_global_estimator(cols, seed).fit(X, T["y"].clip(lower=0))
        n = len(T)
    return {"model": m, "cols": cols, "relative": relative, "kind": "hgb", "n_train": n, "train_end": T["target_date"].max(),
            "n_series": int(T.groupby(["store", "article"]).ngroups)}


def predict_global(fit: dict, G: pd.DataFrame, start, end, fallback: pd.DataFrame | None = None) -> pd.DataFrame:
    """Forecast the target days in [start, end] of every series in G. A store the model never saw is read as an unknown category.
    fallback (relative model only): table with store, article, target_date, baseline, used where a series has no level yet."""
    T = usable_rows(G)[lambda d: (d["target_date"] >= pd.Timestamp(start)) & (d["target_date"] <= pd.Timestamp(end))]
    if T.empty:
        raise ValueError("nothing to forecast")
    if fit["relative"]:
        X, L = CS.relative_design(T, fit["cols"])
        f = np.clip(fit["model"].predict(X), 0, None) * L.to_numpy()
    else:
        f = np.clip(fit["model"].predict(T[fit["cols"]].astype(float)), 0, None)
    out = pd.DataFrame({"store": T["store"].to_numpy(), "article": T["article"].to_numpy(), "target_date": T["target_date"].to_numpy(),
                        "y": T["y"].to_numpy(), "forecast": f})
    out["fallback"] = out["forecast"].isna()
    if fallback is not None and out["fallback"].any():
        key = ["store", "article", "target_date"]
        out = out.merge(fallback[key + ["baseline"]], on=key, how="left")
        out["forecast"] = out["forecast"].fillna(out.pop("baseline"))
    return out


def fit_by_group(G: pd.DataFrame, group_of_article: dict[str, int], cols: list[str], start, h: int = 3, **kw) -> dict[int, dict]:
    """One global model per group of articles (a Week 2 cluster)."""
    return {g: fit_global(G[G["article"].map(group_of_article) == g], cols, start, h, **kw) for g in sorted(set(group_of_article.values()))}


def predict_by_group(fits: dict[int, dict], group_of_article: dict[str, int], G: pd.DataFrame, start, end, **kw) -> pd.DataFrame:
    out = [predict_global(fits[g], G[G["article"].map(group_of_article) == g], start, end, **kw) for g in sorted(fits)]
    return pd.concat(out, ignore_index=True)
