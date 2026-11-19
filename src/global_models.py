"""one global model for several stores and articles instead of one model per series.

Two ways to make the series comparable in one model:
  raw       the features keep their units; store_code, article_code and cluster_code (a Week 2 K-Means article cluster) are
            categorical features, so the trees can tell the series apart. Poisson loss with a log link makes the id effects multiplicative.
  relative  as in the cold-start model of Part 2: level features are divided by the recent level of their own series and the
            target is the ratio to that level. No ids; it can forecast a series that was never in the training data.
Everything is trained once on target days known before the period (same rule as the local models) and then forecasts the period."""
from __future__ import annotations

import pandas as pd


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