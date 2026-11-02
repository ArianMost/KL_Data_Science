"""Charts for the Week 2 clustering notebook. Same style as `plots.py`; one message per chart."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .plots import CAT, DIVERGING, INK2, SURFACE, save_fig, set_style  # noqa: F401  (re-exported)

PALETTE = CAT + ["#8e5bd9", "#9c6b4e", "#5d6b7a"]


def plot_corr(raw: pd.DataFrame, title: str = "Correlation between features"):
    C = raw.corr()
    fig, ax = plt.subplots(figsize=(0.62 * len(C) + 2.6, 0.55 * len(C) + 1.6))
    im = ax.imshow(C, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(C)), C.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(C)), C.columns)
    for i in range(len(C)):
        for j in range(len(C)):
            ax.text(j, i, f"{C.iloc[i, j]:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(C.iloc[i, j]) > 0.7 else "#0b0b0b")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_distributions(raw: pd.DataFrame, title: str = "Feature distributions (before scaling)"):
    n = raw.shape[1]
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 2.2 * rows), squeeze=False)
    for ax, c in zip(axes.ravel(), raw.columns):
        ax.hist(raw[c].dropna(), bins=12, color=CAT[0], edgecolor=SURFACE)
        ax.set_title(c, fontsize=9, color=INK2)
        ax.grid(False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(title, x=0.02, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_k_sweep(sw: pd.DataFrame, chosen: int, elbow: int):
    panels = [("inertia", "Inertia (elbow)", "look for the bend"),
              ("silhouette", "Silhouette", "higher is better"),
              ("calinski_harabasz", "Calinski-Harabasz", "higher is better"),
              ("davies_bouldin", "Davies-Bouldin", "lower is better"),
              ("stability", "Stability (ARI on 80% subsamples)", "higher is better")]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 3.0))
    for ax, (col, ttl, hint) in zip(axes, panels):
        ax.plot(sw["k"], sw[col], marker="o", color=CAT[0], lw=1.5, ms=4)
        ax.axvline(chosen, color=CAT[1], lw=1.2, ls="--")
        if col == "inertia":
            ax.axvline(elbow, color=CAT[2], lw=1.0, ls=":")
        ax.set_title(ttl, fontsize=10, color=INK2)
        ax.set_xlabel(f"k   ({hint})", fontsize=8)
        ax.set_xticks(sw["k"])
    fig.suptitle(f"K-Means for different k (orange dashed = chosen k = {chosen}, green dotted = elbow = {elbow})",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_pca_clusters(coords, var, labels, names=None, title="Clusters on the first two principal components",
                      ax=None, annotate: bool = True):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(7.5, 5.2))
    else:
        fig = ax.figure
    lab = np.asarray(labels)
    for c in sorted(set(lab)):
        m = lab == c
        ax.scatter(coords[m, 0], coords[m, 1], s=70, color=PALETTE[c % len(PALETTE)], edgecolor=SURFACE,
                   linewidth=1, label=f"cluster {c} ({m.sum()})", zorder=3)
    if names is not None and annotate:
        for (x, y), n in zip(coords, names):
            ax.annotate(str(n)[:14], (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7, color=INK2)
    ax.set_xlabel(f"PC 1 ({var[0]:.0%} of variance)")
    ax.set_ylabel(f"PC 2 ({var[1]:.0%} of variance)")
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=8, loc="best")
    if own:
        fig.tight_layout()
    return fig


def plot_profile(profile: pd.DataFrame, title: str = "Cluster profile: mean z-score per feature (0 = average)"):
    z = profile.drop(columns="N")
    fig, ax = plt.subplots(figsize=(0.75 * z.shape[1] + 2.5, 0.55 * len(z) + 1.6))
    im = ax.imshow(z.to_numpy(), cmap=DIVERGING, vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(z.shape[1]), z.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(z)), [f"cluster {i}  (n={int(profile.loc[i, 'N'])})" for i in z.index])
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            v = z.iloc[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 1.3 else "#0b0b0b")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_gmm_bic(sw: pd.DataFrame, best: tuple):
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (ct, g) in enumerate(sw.groupby("cov")):
        ax.plot(g["k"], g["bic"], marker="o", ms=4, lw=1.4, color=PALETTE[i], label=ct)
    ax.scatter([best[1]], [sw[(sw["cov"] == best[0]) & (sw["k"] == best[1])]["bic"].iloc[0]], s=160, facecolor="none",
               edgecolor="#0b0b0b", linewidth=1.5, zorder=4, label="lowest BIC")
    ax.set_xlabel("number of components k")
    ax.set_ylabel("BIC (lower is better)")
    ax.set_title("Gaussian mixture: BIC by k and covariance type")
    ax.legend(title="covariance", fontsize=8)
    fig.tight_layout()
    return fig


def plot_comparison(coords, var, km, gm, names=None, title="K-Means vs Gaussian mixture on the same map"):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), sharex=True, sharey=True)
    plot_pca_clusters(coords, var, km, names, "K-Means", ax=axes[0])
    plot_pca_clusters(coords, var, gm, names, "Gaussian mixture", ax=axes[1])
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_speed(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(df["n"], df["scratch_s"], marker="o", color=CAT[1], label="from scratch (NumPy)")
    ax.plot(df["n"], df["sklearn_s"], marker="o", color=CAT[0], label="scikit-learn")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of points")
    ax.set_ylabel("fit time, seconds (log)")
    ax.set_title("K-Means speed, k = 5, 5 restarts")
    ax.legend()
    fig.tight_layout()
    return fig
