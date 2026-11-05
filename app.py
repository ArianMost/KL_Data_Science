"""Week 2 dashboard: explore article and store clusters.

Run:  streamlit run app.py
Data: data/processed/clusters/ (written by the last cell of notebooks/03_clustering_part3.ipynb). Override with CLUSTER_DIR=/path.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Kaufland demand clusters", layout="wide")
DIR = Path(os.environ.get("CLUSTER_DIR", Path(__file__).parent / "data" / "processed" / "clusters"))
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#8e5bd9", "#d9a21b", "#d6457a", "#4cb5c4", "#7a8a2e", "#9c6b4e", "#5d6b7a"]
HELP = {
    "SEAS_STRENGTH": "monthly swing", "SEAS_COS": "season phase (cos)", "SEAS_SIN": "season phase (sin)",
    "WEEKDAY_AMP": "weekday swing", "NOISE": "daily noise", "TREND": "yearly trend", "ZERO_SHARE": "zero-sales days",
    "PROMO_SHARE": "days on promotion", "PROMO_UPLIFT": "promotion uplift", "SIZE_INDEX": "store size vs chain",
}
ALGOS = {"K-Means": "KMEANS", "Gaussian mixture": "GMM"}


@st.cache_data(show_spinner=False)
def load(path: str):
    p = Path(path)
    tables = {"Articles": pd.read_parquet(p / "article_clusters.parquet"),
              "Stores": pd.read_parquet(p / "store_clusters.parquet")}
    summary = pd.read_parquet(p / "store_article_summary.parquet")
    meta = json.loads((p / "meta.json").read_text()) if (p / "meta.json").exists() else {}
    return tables, summary, meta


def describe(z: pd.Series, n: int = 3) -> str:
    """One sentence for a cluster from its most unusual features (z-score of the cluster mean)."""
    top = z.reindex(z.abs().sort_values(ascending=False).index)[:n]
    parts = [f"{'high' if v > 0 else 'low'} {HELP.get(k, k).lower()}" for k, v in top.items() if abs(v) >= 0.4]
    return ", ".join(parts) if parts else "close to the average on every feature"


if not (DIR / "article_clusters.parquet").exists():
    st.error(f"No clustered data in `{DIR}`. Run notebooks/03_clustering_part3.ipynb first (its last cell saves the files).")
    st.stop()

tables, summary, meta = load(str(DIR))

# ------------------------------------------------------------------ sidebar controls
st.sidebar.title("Controls")
level = st.sidebar.radio("Aggregation level", list(tables), help="Articles: one point per article. Stores: one point per store.")
algo_name = st.sidebar.radio("Algorithm", list(ALGOS), help="Gaussian mixture can also give a confidence per point.")
algo = ALGOS[algo_name]
T = tables[level].copy()
idc, namec = ("ARTICLE_ID", "ARTICLE_NAME") if level == "Articles" else ("STORE_ID", "STORE_ID")
lvl_meta = meta.get(level.lower().rstrip("s"), {})
kept = [c for c in lvl_meta.get("kept", []) if c in T] or [c for c in HELP if c in T]

if level == "Articles" and "UNIT" in T:
    units = st.sidebar.multiselect("Unit", sorted(T["UNIT"].unique()), default=sorted(T["UNIT"].unique()),
                                   help="kg and pieces are different things, filter if you want to look at one.")
    T = T[T["UNIT"].isin(units)]
if algo == "GMM":
    conf = st.sidebar.slider("Minimum confidence (GMM)", 0.0, 1.0, 0.0, 0.05,
                             help="Hide points the mixture model is unsure about.")
    T = T[T["GMM_PROB"] >= conf]

clusters = sorted(T[algo].unique())
shown = st.sidebar.multiselect("Show clusters", clusters, default=clusters, format_func=lambda c: f"Cluster {c}")
focus = st.sidebar.selectbox("Highlight one cluster", ["None"] + [f"Cluster {c}" for c in shown])
view = st.sidebar.radio("Map", ["2D map (PCA)", "Pick two features"])
if view == "Pick two features":
    fx = st.sidebar.selectbox("X axis", kept, index=0, format_func=lambda c: HELP.get(c, c))
    fy = st.sidebar.selectbox("Y axis", kept, index=min(1, len(kept) - 1), format_func=lambda c: HELP.get(c, c))
q = st.sidebar.text_input(f"Find a{'n article' if level == 'Articles' else ' store'}", "")

V = T[T[algo].isin(shown)].copy()
V["CLUSTER"] = V[algo].astype(int)

# ------------------------------------------------------------------ header
st.title("Demand behaviour clusters")
st.caption("Groups of articles or stores that behave alike: seasonality, weekday rhythm, intermittency, promotion response. "
           "Size is not used to form clusters, so read the profile for volume.")
qual = lvl_meta.get(algo.lower(), {})
c1, c2, c3, c4 = st.columns(4)
c1.metric(level, f"{len(V)} of {len(tables[level])}")
c2.metric("Clusters shown", V["CLUSTER"].nunique())
c3.metric("Silhouette", f"{qual['silhouette']:.2f}" if qual.get("silhouette") is not None else "n/a",
          help="-1 to 1. Above 0.5 is a clear structure, below 0.25 is weak.")
c4.metric("Algorithm", algo_name if algo == "KMEANS" else f"{algo_name} ({qual.get('cov', '')})")

sil = qual.get("silhouette")
if sil is not None and not pd.isna(sil) and sil < 0.25:
    st.warning(f"Weak structure (silhouette {sil:.2f}): the clusters overlap. Read them as a rough grouping, not as "
               "distinct types, and check the stability numbers in the notebook before acting on them.")
with st.expander("How these clusters were made"):
    st.markdown(
        f"- **Features used:** {', '.join(HELP.get(k, k) for k in kept) or 'n/a'}\n"
        f"- **Dropped by the correlation filter:** {', '.join(lvl_meta.get('dropped', {})) or 'none'}\n"
        f"- **K-Means:** k = {lvl_meta.get('k_kmeans', 'n/a')}, **Gaussian mixture:** k = {lvl_meta.get('gmm', {}).get('k', 'n/a')} "
        f"({lvl_meta.get('gmm', {}).get('cov', 'n/a')} covariance)\n"
        "- Cluster numbers are sorted by size (0 = largest). Size of sales is not a clustering input; see the profile.")

if V.empty:
    st.warning("Nothing to show with these filters.")
    st.stop()

# ------------------------------------------------------------------ map
xcol, ycol = ("PC1", "PC2") if view.startswith("2D") else (fx, fy)
V["label"] = V[namec].astype(str)
V["state"] = "normal"
if focus != "None":
    V["state"] = np.where(V["CLUSTER"] == int(focus.split()[1]), "focus", "dim")
if q:
    hit = V["label"].str.contains(q, case=False, regex=False)
    st.sidebar.write(f"{int(hit.sum())} match" + ("" if hit.sum() == 1 else "es"))
    for _, r in V[hit].iterrows():
        st.sidebar.info(f"**{r['label']}** is in cluster {int(r['CLUSTER'])}")
fig = go.Figure()
for c in sorted(V["CLUSTER"].unique()):
    s = V[V["CLUSTER"] == c]
    col = PALETTE[c % len(PALETTE)]
    op = np.where(s["state"] == "dim", 0.15, 1.0)
    hover = s["label"] + "<br>cluster " + s["CLUSTER"].astype(str)
    if algo == "GMM":
        hover += "<br>confidence " + s["GMM_PROB"].round(2).astype(str)
    fig.add_trace(go.Scatter(
        x=s[xcol], y=s[ycol], mode="markers+text" if level == "Articles" else "markers",
        text=s["label"].where(s["state"] != "dim", ""), textposition="top center", textfont=dict(size=10),
        marker=dict(size=13, color=col, opacity=op, line=dict(width=1, color="white")),
        name=f"Cluster {c} ({len(s)})", hovertext=hover, hoverinfo="text"))
if q:
    h = V[V["label"].str.contains(q, case=False, regex=False)]
    fig.add_trace(go.Scatter(x=h[xcol], y=h[ycol], mode="markers", name="Search match",
                             marker=dict(size=24, color="rgba(0,0,0,0)", line=dict(width=2.5, color="black")),
                             hoverinfo="skip"))
labx = "PC 1" if view.startswith("2D") else HELP.get(xcol, xcol)
laby = "PC 2" if view.startswith("2D") else HELP.get(ycol, ycol)
fig.update_layout(height=520, margin=dict(l=10, r=10, t=10, b=10), xaxis_title=labx, yaxis_title=laby,
                  legend=dict(orientation="h", y=-0.15), template="plotly_white")
st.plotly_chart(fig)
if view.startswith("2D"):
    st.caption(f"PCA squeezes all features into two axes ({lvl_meta.get('pca_var', 0):.0%} of the variance kept). "
               "Distances on the map are approximate.")

# ------------------------------------------------------------------ profile
st.subheader("Cluster profile")
target = V if focus == "None" else V[V["CLUSTER"] == int(focus.split()[1])]
pick = st.selectbox("Cluster", sorted(target["CLUSTER"].unique()), format_func=lambda c: f"Cluster {c}") \
    if focus == "None" else int(focus.split()[1])
mem = V[V["CLUSTER"] == pick]
pop = tables[level]
zpop = (pop[kept] - pop[kept].mean()) / pop[kept].std(ddof=0).replace(0, 1)
z = zpop.loc[mem.index.intersection(zpop.index)].mean() if len(mem) else pd.Series(dtype=float)
st.markdown(f"**Cluster {pick}**: {len(mem)} {level.lower()}. This group has {describe(z)}.")

tab1, tab2, tab3 = st.tabs(["Sales and top articles", "Behaviour fingerprint", "All clusters compared"])
with tab1:
    if level == "Articles":
        m = mem.sort_values("MEAN_DAILY_QTY", ascending=False)
        cols = st.columns(max(1, m["UNIT"].nunique()))
        for col, (u, g) in zip(cols, m.groupby("UNIT")):
            col.metric(f"Average daily sales per store ({u})", f"{g['MEAN_DAILY_QTY'].mean():.1f}")
        st.dataframe(m[["ARTICLE_NAME", "UNIT", "MEAN_DAILY_QTY"]].rename(
            columns={"ARTICLE_NAME": "Article", "MEAN_DAILY_QTY": "Avg daily sales per store"}).round(2),
            hide_index=True)
    else:
        ss = summary[summary["STORE_ID"].isin(mem["STORE_ID"])]
        by = ss.groupby(["ARTICLE_NAME", "UNIT"], as_index=False)["MEAN_DAILY_QTY"].mean().sort_values(
            "MEAN_DAILY_QTY", ascending=False)
        cols = st.columns(max(1, by["UNIT"].nunique()))
        for col, (u, g) in zip(cols, by.groupby("UNIT")):
            col.metric(f"Average daily sales per article ({u})", f"{g['MEAN_DAILY_QTY'].mean():.1f}")
        st.write("Top articles in these stores (average daily sales per store):")
        st.dataframe(by.head(10).rename(columns={"ARTICLE_NAME": "Article", "MEAN_DAILY_QTY": "Avg daily sales"}).round(2),
                     hide_index=True)
with tab2:
    bar = px.bar(x=[HELP.get(k, k) for k in z.index], y=z.values, labels={"x": "", "y": "vs average (z-score)"},
                 color=np.where(z.values >= 0, "above average", "below average"),
                 color_discrete_map={"above average": "#eb6834", "below average": "#2a78d6"})
    bar.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), template="plotly_white", legend_title="")
    st.plotly_chart(bar)
    st.caption("0 = average of all items. A bar of +1 means one standard deviation above the average.")
with tab3:
    allz = zpop.assign(CLUSTER=pop[algo]).groupby("CLUSTER").mean()
    heat = px.imshow(allz.rename(columns=HELP).T, color_continuous_scale="RdBu_r", zmin=-2, zmax=2, aspect="auto",
                     labels=dict(x="Cluster", y="", color="z"))
    heat.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(heat)

# ------------------------------------------------------------------ members and download
with st.expander(f"Members of the selected clusters ({len(V)})"):
    show = [c for c in [namec, "UNIT", "CLUSTER", "GMM_PROB"] if c in V] + kept
    st.dataframe(V[show].round(3), hide_index=True)
export = V.drop(columns=["label", "state"])
st.download_button("Download selected clusters (.csv)", export.to_csv(index=False).encode("utf-8"),
                   file_name=f"{level.lower()}_{algo.lower()}_clusters.csv", mime="text/csv")
