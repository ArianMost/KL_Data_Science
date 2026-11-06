"""Bonus: K-Means written with Python and NumPy only (Lloyd's algorithm + k-means++ start)."""
from __future__ import annotations

import numpy as np


class KMeansScratch:
    """K-Means. API follows scikit-learn: fit, predict, labels_, cluster_centers_, inertia_, n_iter_.

    Steps (Lloyd's algorithm):
      1. choose k starting centres (k-means++: spread them out, far points are more likely)
      2. assign every point to its nearest centre
      3. move every centre to the mean of its points
      4. repeat 2-3 until the centres stop moving (tol) or max_iter
    The whole run is repeated n_init times from different starts; the run with the lowest inertia
    (sum of squared distances to the own centre) wins, because K-Means only finds a local optimum.
    """

    def __init__(self, n_clusters: int = 3, n_init: int = 10, max_iter: int = 300, tol: float = 1e-4,
                 init: str = "k-means++", random_state: int | None = None):
        self.n_clusters, self.n_init, self.max_iter, self.tol = n_clusters, n_init, max_iter, tol
        self.init, self.random_state = init, random_state

    # -- helpers
    @staticmethod
    def _sqdist(X: np.ndarray, C: np.ndarray) -> np.ndarray:
        # |x - c|^2 = |x|^2 - 2 x.c + |c|^2, no Python loop and no (n, k, d) array
        return (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :]

    def _init_centres(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = len(X)
        if self.init == "random":
            return X[rng.choice(n, self.n_clusters, replace=False)].copy()
        C = [X[rng.integers(n)]]
        d2 = np.maximum(self._sqdist(X, np.array(C)).ravel(), 0)
        for _ in range(1, self.n_clusters):
            p = d2 / d2.sum() if d2.sum() > 0 else np.full(n, 1 / n)
            C.append(X[rng.choice(n, p=p)])
            d2 = np.minimum(d2, np.maximum(self._sqdist(X, np.array(C[-1:])).ravel(), 0))
        return np.array(C)

    def _run(self, X: np.ndarray, rng: np.random.Generator):
        C = self._init_centres(X, rng)
        for it in range(1, self.max_iter + 1):
            D = self._sqdist(X, C)
            lab = D.argmin(1)
            newC = C.copy()
            for j in range(self.n_clusters):
                m = lab == j
                if m.any():
                    newC[j] = X[m].mean(0)
                else:                                      # empty cluster: restart it at the worst-fitted point
                    newC[j] = X[D[np.arange(len(X)), lab].argmax()]
            shift = ((newC - C) ** 2).sum()
            C = newC
            if shift <= self.tol:
                break
        D = self._sqdist(X, C)
        lab = D.argmin(1)
        inertia = float(np.maximum(D[np.arange(len(X)), lab], 0).sum())
        return C, lab, inertia, it

    # -- public API
    def fit(self, X) -> "KMeansScratch":
        X = np.asarray(X, dtype=float)
        if len(X) < self.n_clusters:
            raise ValueError("fewer points than clusters")
        rng = np.random.default_rng(self.random_state)
        best = None
        for _ in range(self.n_init):
            res = self._run(X, rng)
            if best is None or res[2] < best[2]:
                best = res
        self.cluster_centers_, self.labels_, self.inertia_, self.n_iter_ = best
        return self

    def predict(self, X) -> np.ndarray:
        return self._sqdist(np.asarray(X, dtype=float), self.cluster_centers_).argmin(1)

    def fit_predict(self, X) -> np.ndarray:
        return self.fit(X).labels_
