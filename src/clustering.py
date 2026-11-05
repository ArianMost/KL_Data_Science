"""Week 2, Parts 2 and 3: K-Means baseline, Gaussian mixture as the advanced algorithm, comparison, saving."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             normalized_mutual_info_score, silhouette_score)
from sklearn.mixture import GaussianMixture

SEED = 42


# ----------------------------------------------------------------------------- K-Means
def kmeans_sweep(Z: pd.DataFrame, ks=range(2, 9), n_boot: int = 20, seed: int = SEED) -> pd.DataFrame:
    """K-Means for every k with four metrics and a stability score.

    inertia            sum of squared distances to the own centre (falls with k; look for the elbow)
    silhouette         -1..1, how much closer a point is to its own cluster than to the next one (higher = better)
    calinski_harabasz  between / within cluster variance (higher = better)
    davies_bouldin     average similarity of each cluster to its nearest one (lower = better)
    stability          mean adjusted Rand index between the full fit and fits on 80% bootstrap-free subsamples
    """
    X = Z.to_numpy()
    rng = np.random.default_rng(seed)
    rows = []
    for k in ks:
        if k >= len(X):
            break
        km = KMeans(k, n_init=50, random_state=seed).fit(X)   # same settings as fit_kmeans, so sweep and final model agree
        lab = km.labels_
        ok = len(set(lab)) > 1
        ari = []
        for _ in range(n_boot):
            idx = rng.choice(len(X), int(0.8 * len(X)), replace=False)
            sub = KMeans(k, n_init=5, random_state=int(rng.integers(1e6))).fit(X[idx]).labels_
            ari.append(adjusted_rand_score(lab[idx], sub))
        rows.append({"k": k, "min_size": int(np.bincount(lab).min()), "inertia": km.inertia_,
                     "silhouette": silhouette_score(X, lab) if ok else np.nan,
                     "calinski_harabasz": calinski_harabasz_score(X, lab) if ok else np.nan,
                     "davies_bouldin": davies_bouldin_score(X, lab) if ok else np.nan,
                     "stability": float(np.mean(ari))})
    return pd.DataFrame(rows)


def elbow_k(sweep: pd.DataFrame) -> int:
    """Elbow by the largest distance from the line between the first and last inertia point."""
    k, y = sweep["k"].to_numpy(float), sweep["inertia"].to_numpy(float)
    if len(k) < 3:
        return int(k[0])
    p1, p2 = np.array([k[0], y[0]]), np.array([k[-1], y[-1]])
    v = (p2 - p1) / np.linalg.norm(p2 - p1)
    pts = np.c_[k, y] - p1
    dist = np.abs(pts[:, 0] * v[1] - pts[:, 1] * v[0])
    return int(k[dist.argmax()])


def choose_k(sweep: pd.DataFrame, min_k: int = 3, min_size: int = 3) -> int:
    """Highest silhouette among k >= min_k whose smallest cluster has at least `min_size` items.

    k = 2 usually wins by splitting 'big' from 'small', which says little, so it is excluded by min_k.
    With few points the silhouette also keeps rising when single items become their own cluster
    (a one-item cluster scores 0 and makes the others tighter), so tiny clusters are excluded by min_size.
    """
    s = sweep[(sweep["k"] >= min_k)].dropna(subset=["silhouette"])
    if "min_size" in s:
        s = s[s["min_size"] >= min_size]
    return int(s.loc[s["silhouette"].idxmax(), "k"]) if len(s) else int(sweep["k"].iloc[0])


def fit_kmeans(Z: pd.DataFrame, k: int, seed: int = SEED) -> np.ndarray:
    return KMeans(k, n_init=50, random_state=seed).fit_predict(Z.to_numpy())


# ----------------------------------------------------------------------------- Gaussian mixture (advanced)
def gmm_sweep(Z: pd.DataFrame, ks=range(1, 8), cov_types=("spherical", "diag", "tied", "full"),
              seed: int = SEED, reg_covar: float = 1e-2) -> pd.DataFrame:
    """BIC and AIC for every k and covariance type. Lower BIC = better trade-off between fit and number of parameters."""
    X = Z.to_numpy()
    rows = []
    for ct in cov_types:
        for k in ks:
            if k >= len(X):
                continue
            g = GaussianMixture(k, covariance_type=ct, n_init=10, reg_covar=reg_covar, random_state=seed).fit(X)
            rows.append({"cov": ct, "k": k, "bic": g.bic(X), "aic": g.aic(X), "converged": g.converged_})
    return pd.DataFrame(rows)


def fit_gmm(Z: pd.DataFrame, k: int, cov: str, seed: int = SEED, reg_covar: float = 1e-2):
    """Returns hard labels, the probability of the assigned cluster, and the fitted model."""
    g = GaussianMixture(k, covariance_type=cov, n_init=20, reg_covar=reg_covar, random_state=seed).fit(Z.to_numpy())
    P = g.predict_proba(Z.to_numpy())
    return P.argmax(1), P.max(1), g


# ----------------------------------------------------------------------------- shared helpers
def pca_2d(Z: pd.DataFrame, seed: int = SEED):
    """First two principal components for plotting, and the share of variance they keep."""
    p = PCA(2, random_state=seed).fit(Z.to_numpy())
    return p.transform(Z.to_numpy()), p.explained_variance_ratio_, p


def quality(Z: pd.DataFrame, labels) -> dict:
    lab = np.asarray(labels)
    n = len(set(lab))
    if n < 2 or n >= len(lab):
        return {"clusters": n, "silhouette": np.nan, "davies_bouldin": np.nan}
    return {"clusters": n, "silhouette": silhouette_score(Z.to_numpy(), lab),
            "davies_bouldin": davies_bouldin_score(Z.to_numpy(), lab)}


def compare(a, b) -> dict:
    """Agreement between two labelings (1 = identical grouping, ~0 = unrelated)."""
    return {"ARI": adjusted_rand_score(a, b), "NMI": normalized_mutual_info_score(a, b)}


def relabel_by_size(labels) -> np.ndarray:
    """Cluster 0 = largest, 1 = next, ... so that numbers are stable between runs."""
    s = pd.Series(labels)
    order = {old: new for new, old in enumerate(s.value_counts().index)}
    return s.map(order).to_numpy()


def cluster_profile(raw: pd.DataFrame, labels) -> pd.DataFrame:
    """Mean of every feature per cluster, in z-score units of the whole population (0 = average)."""
    z = (raw - raw.mean()) / raw.std(ddof=0)
    g = z.assign(CLUSTER=np.asarray(labels)).groupby("CLUSTER").mean()
    g.insert(0, "N", pd.Series(np.asarray(labels)).value_counts().sort_index())
    return g


# ----------------------------------------------------------------------------- saving for the dashboard
def build_cluster_table(F: pd.DataFrame, id_col: str, prep, km_labels, gmm_labels, gmm_prob) -> pd.DataFrame:
    coords, _, _ = pca_2d(prep.scaled)
    out = F.copy()
    out["KMEANS"] = np.asarray(km_labels)
    out["GMM"] = np.asarray(gmm_labels)
    out["GMM_PROB"] = np.asarray(gmm_prob)
    out["PC1"], out["PC2"] = coords[:, 0], coords[:, 1]
    return out


def article_summary(x: pd.DataFrame) -> pd.DataFrame:
    """Small table the dashboard uses for cluster profiles: mean quantity per store-article-day."""
    g = (x.groupby(["STORE_ID", "ARTICLE_ID"], observed=True)
         .agg(ARTICLE_NAME=("ARTICLE_NAME", "first"), UNIT=("UNIT", "first"), MEAN_DAILY_QTY=("QUANTITY", "mean"),
              DAYS=("DATE", "nunique")).reset_index())
    g["ARTICLE_NAME"], g["UNIT"] = g["ARTICLE_NAME"].astype(str), g["UNIT"].astype(str)
    return g


def save_outputs(out_dir: str | Path, article_tbl: pd.DataFrame, store_tbl: pd.DataFrame, summary: pd.DataFrame,
                 meta: dict | None = None) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {"article_clusters.parquet": article_tbl, "store_clusters.parquet": store_tbl,
             "store_article_summary.parquet": summary}
    paths = []
    for name, df in files.items():
        df.to_parquet(out / name, index=False)
        paths.append(out / name)
    if meta is not None:
        import json
        (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
        paths.append(out / "meta.json")
    return paths