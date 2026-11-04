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
        km = KMeans(k, n_init=20, random_state=seed).fit(X)
        lab = km.labels_
        ok = len(set(lab)) > 1
        ari = []
        for _ in range(n_boot):
            idx = rng.choice(len(X), int(0.8 * len(X)), replace=False)
            sub = KMeans(k, n_init=5, random_state=int(rng.integers(1e6))).fit(X[idx]).labels_
            ari.append(adjusted_rand_score(lab[idx], sub))
        rows.append({"k": k, "inertia": km.inertia_,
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


def choose_k(sweep: pd.DataFrame, min_k: int = 3) -> int:
    """Highest silhouette among k >= min_k (k = 2 usually wins by splitting 'big' from 'small', which says little)."""
    s = sweep[sweep["k"] >= min_k].dropna(subset=["silhouette"])
    return int(s.loc[s["silhouette"].idxmax(), "k"]) if len(s) else int(sweep["k"].iloc[0])


def fit_kmeans(Z: pd.DataFrame, k: int, seed: int = SEED) -> np.ndarray:
    return KMeans(k, n_init=50, random_state=seed).fit_predict(Z.to_numpy())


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

