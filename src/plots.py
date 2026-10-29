"""Shared style, data preparation and chart helpers for the EDA notebook (Part 3).

Conventions used by every chart:
  * KG and ST are never added together: each unit gets its own panel or colour.
  * Demand statistics use `demand_frame`: open, listed, orderable days and no returns/corrections.
    Zero-filled rows ARE included (they are real zero recorded sales); charts that must not
    include them say so and use `observed_only`.
  * One y axis per panel (no dual axes), thin lines, recessive grid, direct text for the key number.
  * Categorical colours are the validated default palette in its fixed order; the heatmap uses a
    blue-grey-orange diverging scale centred on "average".
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .audit import legal_closure_dates

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
UNIT_COLOR = {"KG": CAT[0], "ST": CAT[1]}
UNIT_LABEL = {"KG": "kilograms (KG)", "ST": "pieces (ST)"}
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_orange", [CAT[0], "#e9e8e4", CAT[1]])
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# ----------------------------------------------------------------------------- setup
def project_root() -> Path:
    """Project folder, whether the notebook runs from notebooks/ or from the project root."""
    for p in (Path.cwd(), Path.cwd().parent):
        if (p / "src").exists():
            return p
    return Path.cwd()


def set_style() -> None:
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "lines.linewidth": 1.8, "font.size": 10, "axes.titlesize": 11.5,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 110,
        "legend.frameon": False, "legend.fontsize": 9,
    })


def save_fig(fig, name: str) -> Path:
    """Save one figure into reports/figures (or $FIG_DIR) with a consistent name and resolution."""
    out = Path(os.environ.get("FIG_DIR", project_root() / "reports" / "figures"))
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    return path


# ----------------------------------------------------------------------------- data
def load_eda(path: str | Path | None = None) -> pd.DataFrame:
    """Read the consolidated dataset and add calendar columns. Path: argument > $EDA_DATA > default."""
    path = path or os.environ.get("EDA_DATA", project_root() / "data" / "processed" / "consolidated.parquet")
    d = pd.read_parquet(path)
    d["DATE"] = pd.to_datetime(d["DATE"])
    for c in ("IS_OPEN", "IS_ORDERABLE", "IS_LISTED"):
        d[c] = d[c].fillna(False).astype(bool)
    d["YEAR"] = d["DATE"].dt.year.astype("int16")
    d["MONTH"] = d["DATE"].dt.month.astype("int8")
    d["WEEKDAY"] = d["DATE"].dt.dayofweek.astype("int8")
    return d


def demand_frame(d: pd.DataFrame, orderable_only: bool = True) -> pd.DataFrame:
    """Rows that describe normal demand: open, listed, (orderable) days and no non-positive quantities."""
    keep = d["IS_OPEN"] & d["IS_LISTED"] & ~d["IS_NONPOSITIVE_QTY"]
    if orderable_only:
        keep &= d["IS_ORDERABLE"]
    return d[keep]


def store_day_totals(x: pd.DataFrame) -> pd.DataFrame:
    """Total quantity per unit, store and day (all articles of one unit added up)."""
    return (x.groupby(["UNIT", "STORE_ID", "DATE"], observed=True)["QUANTITY"].sum().reset_index()
            .assign(WEEKDAY=lambda s: s["DATE"].dt.dayofweek, MONTH=lambda s: s["DATE"].dt.month))


def daily_store_mean(sd: pd.DataFrame) -> pd.DataFrame:
    """Average store-day total per unit and date, plus the number of reporting stores."""
    return (sd.groupby(["UNIT", "DATE"], observed=True)["QUANTITY"].agg(QUANTITY="mean", n_stores="size").reset_index())


def _ci(g: pd.DataFrame) -> pd.DataFrame:
    g = g.copy()
    g["ci"] = 1.96 * g["std"] / np.sqrt(g["count"].clip(lower=1))
    return g


def _units(df: pd.DataFrame) -> list[str]:
    return [u for u in ("KG", "ST") if u in set(df["UNIT"].astype(str))]


# ----------------------------------------------------------------------------- 1. demand over time
def weekly_totals(x: pd.DataFrame) -> pd.DataFrame:
    """Weekly (Mon-Sun) total quantity per unit over complete weeks only."""
    lo, hi = x["DATE"].min(), x["DATE"].max()
    first = lo + pd.Timedelta(days=(7 - lo.dayofweek) % 7)
    last = hi - pd.Timedelta(days=(hi.dayofweek + 1) % 7)
    w = x[(x["DATE"] >= first) & (x["DATE"] <= last)].copy()
    w["WEEK"] = w["DATE"].dt.to_period("W-SUN").dt.start_time
    return w.groupby(["UNIT", "WEEK"], observed=True)["QUANTITY"].sum().reset_index()


def plot_weekly(w: pd.DataFrame, title: str = "Weekly demand, all stores"):
    units = _units(w)
    fig, axes = plt.subplots(len(units), 1, figsize=(10, 2.9 * len(units)), sharex=True, squeeze=False)
    cl = legal_closure_dates(range(w["WEEK"].min().year, w["WEEK"].max().year + 1))
    marks = cl[cl["holiday"].isin(["Christmas Day", "Easter Monday"])]
    for ax, u in zip(axes[:, 0], units):
        s = w[w["UNIT"].astype(str) == u].sort_values("WEEK")
        ax.plot(s["WEEK"], s["QUANTITY"], color=UNIT_COLOR[u])
        ax.set_ylim(bottom=0)
        ax.set_ylabel(f"quantity per week ({u})")
        ax.set_title(UNIT_LABEL[u], fontsize=10, color=INK2)
        for _, r in marks.iterrows():
            if s["WEEK"].min() <= r["date"] <= s["WEEK"].max():
                ax.axvline(r["date"], color=INK2, lw=0.6, ls=(0, (2, 3)), alpha=0.7)
    for _, r in marks.iterrows():
        if w["WEEK"].min() <= r["date"] <= w["WEEK"].max():
            axes[0, 0].text(r["date"], axes[0, 0].get_ylim()[1], r["holiday"].split()[0], rotation=90,
                            va="top", ha="right", fontsize=7.5, color=INK2)
    fig.suptitle(title, x=0.125, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- 2. seasonality
def seasonal_index(x: pd.DataFrame, unit: str, top: int = 12) -> pd.DataFrame:
    """Average row quantity by article and month, divided by the article's own average (1.0 = typical)."""
    u = x[x["UNIT"].astype(str) == unit]
    order = u.groupby("ARTICLE_NAME", observed=True)["QUANTITY"].sum().nlargest(top).index
    m = (u[u["ARTICLE_NAME"].isin(order)].groupby(["ARTICLE_NAME", "MONTH"], observed=True)["QUANTITY"]
         .mean().unstack("MONTH").reindex(columns=range(1, 13)))
    return m.div(m.mean(axis=1), axis=0).reindex(order)


def plot_seasonality(x: pd.DataFrame, top: int = 12, title: str = "Seasonality: average demand by month vs the article's own average"):
    units = _units(x)
    fig, axes = plt.subplots(1, len(units), figsize=(7.2 * len(units), 0.38 * top + 2.2), squeeze=False)
    im = None
    for ax, u in zip(axes[0], units):
        idx = seasonal_index(x, u, top)
        im = ax.imshow(np.log2(idx.clip(0.25, 4).to_numpy(dtype=float)), cmap=DIVERGING, vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(12), MONTHS, fontsize=8)
        ax.set_yticks(range(len(idx)), [str(i)[:22] for i in idx.index], fontsize=8)
        ax.grid(False)
        ax.set_title(UNIT_LABEL[u], fontsize=10, color=INK2)
        for (i, j), v in np.ndenumerate(idx.to_numpy(dtype=float)):
            if np.isfinite(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.5, color=INK)
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.7, pad=0.02, ticks=[-1, 0, 1])
    cb.ax.set_yticklabels(["0.5x", "average", "2x"])
    cb.outline.set_visible(False)
    fig.suptitle(title, x=0.125, ha="left", fontsize=12, fontweight="bold")
    return fig


# ----------------------------------------------------------------------------- 3. weekday and month
def pattern_stats(sd: pd.DataFrame, by: str) -> pd.DataFrame:
    return _ci(sd.groupby(["UNIT", by], observed=True)["QUANTITY"].agg(["mean", "std", "count"]).reset_index())


def plot_patterns(sd: pd.DataFrame, title: str = "Average store-day total by weekday and month"):
    units = _units(sd)
    fig, axes = plt.subplots(len(units), 2, figsize=(11, 2.8 * len(units)), squeeze=False)
    wd, mo = pattern_stats(sd, "WEEKDAY"), pattern_stats(sd, "MONTH")
    for r, u in enumerate(units):
        a = wd[wd["UNIT"].astype(str) == u].sort_values("WEEKDAY")
        ax = axes[r, 0]
        ax.bar(a["WEEKDAY"], a["mean"], yerr=a["ci"], color=UNIT_COLOR[u], width=0.65, ecolor=INK2,
               error_kw={"lw": 0.9, "capsize": 2})
        ax.set_xticks(range(7), WEEKDAYS)
        ax.set_ylabel(f"mean per store-day ({u})")
        b = mo[mo["UNIT"].astype(str) == u].sort_values("MONTH")
        ax = axes[r, 1]
        ax.plot(b["MONTH"], b["mean"], color=UNIT_COLOR[u], marker="o", ms=4)
        ax.fill_between(b["MONTH"], b["mean"] - b["ci"], b["mean"] + b["ci"], color=UNIT_COLOR[u], alpha=0.18, lw=0)
        ax.set_xticks(range(1, 13), MONTHS, fontsize=8)
        ax.set_ylim(bottom=0)
        if r == 0:
            axes[r, 0].set_title("By weekday (bars: mean, whiskers: 95% CI)", fontsize=10, color=INK2)
            ax.set_title("By month (line: mean, band: 95% CI)", fontsize=10, color=INK2)
    fig.suptitle(title, x=0.07, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- 4. holidays and closures
def holiday_effects(dm: pd.DataFrame, max_gap_days: int = 4, baseline_weeks: tuple = (1, 2, 3)) -> pd.DataFrame:
    """Ratio of the last open day before / first open day after each legal closure to a normal day.

    The baseline is the mean of the same weekday +-1..3 weeks away, skipping days next to any closure.
    Consecutive closures (25 and 26 Dec) form one block. A ratio below 1 means less demand than normal.
    """
    cl = legal_closure_dates(range(dm["DATE"].min().year, dm["DATE"].max().year + 1))
    full = cl[cl["type"] == "full closure"].sort_values("date").reset_index(drop=True)
    near = {c + pd.Timedelta(days=k) for c in full["date"] for k in (-1, 0, 1)}
    block = (full["date"].diff().dt.days.fillna(99) > 1).cumsum()
    blocks = full.groupby(block).agg(start=("date", "min"), end=("date", "max"), holiday=("holiday", "first"))
    rows = []
    for unit, g in dm.groupby("UNIT", observed=True):
        s = g.set_index("DATE")["QUANTITY"]
        n = g.set_index("DATE")["n_stores"]
        s = s[n >= 0.5 * n.median()].sort_index()
        if s.empty:
            continue

        def base(day):
            vals = [s[day + pd.Timedelta(weeks=k * sgn)] for k in baseline_weeks for sgn in (-1, 1)
                    if (day + pd.Timedelta(weeks=k * sgn)) in s.index and (day + pd.Timedelta(weeks=k * sgn)) not in near]
            return np.mean(vals) if len(vals) >= 2 else np.nan

        for _, b in blocks.iterrows():
            if b["start"] < s.index.min() or b["end"] > s.index.max():
                continue
            before, after = s.index[s.index < b["start"]], s.index[s.index > b["end"]]
            for when, day in (("day before", before.max() if len(before) else None),
                              ("day after", after.min() if len(after) else None)):
                gap = abs((day - (b["start"] if when == "day before" else b["end"])).days) if day is not None else 99
                if day is None or gap > max_gap_days:
                    continue
                bl = base(day)
                if np.isfinite(bl) and bl > 0:
                    rows.append({"UNIT": str(unit), "holiday": b["holiday"], "year": day.year, "when": when,
                                 "ratio": s[day] / bl})
    return pd.DataFrame(rows, columns=["UNIT", "holiday", "year", "when", "ratio"])


def plot_holidays(he: pd.DataFrame, title: str = "Demand next to legal closures vs a normal day of the same weekday"):
    order = list(dict.fromkeys(he["holiday"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.55 * len(order) + 1.8), sharey=True)
    for ax, when in zip(axes, ("day before", "day after")):
        for u in _units(he):
            s = he[(he["when"] == when) & (he["UNIT"] == u)]
            ax.scatter(s["ratio"], [order.index(h) + (0.12 if u == "ST" else -0.12) for h in s["holiday"]],
                       s=34, color=UNIT_COLOR[u], edgecolor=SURFACE, linewidth=1, label=UNIT_LABEL[u], zorder=3)
        ax.axvline(1, color=INK2, lw=0.8)
        ax.set_title(when.capitalize() + " the closure", fontsize=10, color=INK2)
        ax.set_xlabel("demand vs normal day (1.0 = normal)")
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(order)), order)
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower right")
    fig.suptitle(title, x=0.125, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- 5. christmas and easter
def pick_articles(x: pd.DataFrame, keywords: list[str], n: int = 4) -> tuple[list[str], bool]:
    """Articles whose name contains a keyword (case-insensitive); falls back to the top-n by volume."""
    names = x["ARTICLE_NAME"].astype(str).drop_duplicates()
    hit = [a for a in names if any(k.lower() in a.lower() for k in keywords)]
    if hit:
        vol = x[x["ARTICLE_NAME"].astype(str).isin(hit)].groupby("ARTICLE_NAME", observed=True)["QUANTITY"].sum()
        return vol.sort_values(ascending=False).head(n).index.astype(str).tolist(), True
    top = x.groupby("ARTICLE_NAME", observed=True)["QUANTITY"].sum().nlargest(n).index.astype(str).tolist()
    return top, False


def event_series(x: pd.DataFrame, article: str, anchors: dict[int, pd.Timestamp], days: int = 21) -> pd.DataFrame:
    """Mean quantity per store-article-day for one article, days before the anchor date of each year, as an index."""
    a = x[x["ARTICLE_NAME"].astype(str) == article].groupby("DATE")["QUANTITY"].mean()
    out = []
    for year, anchor in anchors.items():
        w = a.reindex(pd.date_range(anchor - pd.Timedelta(days=days), anchor))
        if w.notna().sum() < days // 2:
            continue
        idx = w / w.mean()
        out.append(pd.DataFrame({"year": year, "offset": (w.index - anchor).days, "index": idx.to_numpy()}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["year", "offset", "index"])


def event_anchors(years) -> dict[str, dict[int, pd.Timestamp]]:
    from dateutil.easter import easter
    return {"Christmas": {y: pd.Timestamp(y, 12, 24) for y in years},
            "Easter": {y: pd.Timestamp(easter(y)) for y in years}}


def plot_events(x: pd.DataFrame, articles: list[str], years, days: int = 21,
                title: str = "Daily demand before Christmas Eve and Easter Sunday (index: window average = 1)"):
    anchors = event_anchors(years)
    fig, axes = plt.subplots(len(articles), 2, figsize=(11, 2.3 * len(articles)), sharex="col", squeeze=False)
    yrs = sorted(years)
    for r, art in enumerate(articles):
        for c, ev in enumerate(("Christmas", "Easter")):
            ax = axes[r, c]
            s = event_series(x, art, anchors[ev], days)
            for y, g in s.groupby("year"):
                ax.plot(g["offset"], g["index"], color=CAT[yrs.index(y) % len(CAT)], lw=1.3, label=str(y))
            ax.axhline(1, color=INK2, lw=0.6)
            if r == 0:
                ax.set_title({"Christmas": "Days before 24 Dec", "Easter": "Days before Easter Sunday"}[ev],
                             fontsize=10, color=INK2)
            if c == 0:
                ax.set_ylabel(art[:20], fontsize=8.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right", ncol=len(labels), bbox_to_anchor=(0.98, 0.995))
    fig.suptitle(title, x=0.07, ha="left", fontsize=12, fontweight="bold", y=1.0)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- 6. promotions
PROMO_BINS = [0, 0.1, 0.2, 0.3, 0.4, 1.01]
PROMO_LABELS = ["<10%", "10-20%", "20-30%", "30-40%", "40%+"]


def promo_uplift(x: pd.DataFrame) -> pd.DataFrame:
    """Row quantity relative to the same store-article's average on days WITHOUT any promotion, by discount band."""
    key = ["STORE_ID", "ARTICLE_ID"]
    base = x[~x["IS_PROMO"]].groupby(key, observed=True)["QUANTITY"].mean().rename("BASE").reset_index()
    p = x[x["IS_PROMO"] & ~x["IS_PROMO_NOT_CHEAPER"]].merge(base, on=key, how="inner")
    p = p[p["BASE"] > 0].copy()
    p["RATIO"] = p["QUANTITY"] / p["BASE"]
    p["BAND"] = pd.cut(p["DISCOUNT_PCT"].astype(float), PROMO_BINS, labels=PROMO_LABELS, right=False)
    g = (p.groupby(["UNIT", "BAND"], observed=True)["RATIO"].agg(["mean", "median", "std", "count"]).reset_index())
    return _ci(g)


def plot_promo(g: pd.DataFrame, title: str = "Demand on promotion days vs the same store-article's non-promotion average"):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for k, u in enumerate(_units(g)):
        s = g[g["UNIT"].astype(str) == u]
        xs = [PROMO_LABELS.index(b) + (k - 0.5) * 0.18 for b in s["BAND"]]
        ax.errorbar(xs, s["mean"], yerr=s["ci"], fmt="o", color=UNIT_COLOR[u], ecolor=UNIT_COLOR[u], ms=6,
                    mfc=UNIT_COLOR[u], mec=SURFACE, elinewidth=1.2, capsize=2.5, label=UNIT_LABEL[u], zorder=3)
    ax.axhline(1, color=INK2, lw=0.8)
    ax.set_xticks(range(len(PROMO_LABELS)), PROMO_LABELS)
    ax.set_xlabel("discount versus regular price")
    ax.set_ylabel("quantity vs non-promotion average (1.0 = same)")
    ax.legend(loc="upper left")
    ax.set_title(title)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- 7. articles and stores
def pareto(x: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for u in _units(x):
        v = x[x["UNIT"].astype(str) == u].groupby("ARTICLE_ID", observed=True)["QUANTITY"].sum().sort_values(ascending=False)
        v = v.clip(lower=0)
        rows.append(pd.DataFrame({"UNIT": u, "article_share": (np.arange(len(v)) + 1) / len(v),
                                  "volume_share": (v.cumsum() / v.sum()).to_numpy()}))
    return pd.concat(rows, ignore_index=True)


def plot_pareto(p: pd.DataFrame, title: str = "Share of volume coming from the top articles"):
    fig, ax = plt.subplots(figsize=(7, 4))
    for u in _units(p):
        s = p[p["UNIT"] == u]
        ax.plot(s["article_share"] * 100, s["volume_share"] * 100, color=UNIT_COLOR[u], label=UNIT_LABEL[u])
        top20 = s.iloc[(s["article_share"] - 0.2).abs().argmin()]
        ax.scatter([top20["article_share"] * 100], [top20["volume_share"] * 100], color=UNIT_COLOR[u],
                   edgecolor=SURFACE, s=40, zorder=3)
        ax.annotate(f"top 20% of articles: {top20['volume_share'] * 100:.0f}% of volume",
                    (top20["article_share"] * 100, top20["volume_share"] * 100), xytext=(8, -14 if u == "ST" else 8),
                    textcoords="offset points", fontsize=8.5, color=INK)
    ax.set_xlabel("articles, ranked by volume (% of articles)")
    ax.set_ylabel("cumulative share of volume (%)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 102)
    ax.legend(loc="lower right")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def store_profile(sd: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    stores = d.drop_duplicates("STORE_ID")[["STORE_ID", "NUM_RESIDENTS", "SALES_AREA", "OPERATING_AREA"]]
    m = sd.groupby(["UNIT", "STORE_ID"], observed=True)["QUANTITY"].mean().rename("MEAN_STORE_DAY").reset_index()
    return m.merge(stores, on="STORE_ID", how="left")


def plot_store_profile(sp: pd.DataFrame, title: str = "Average store-day total vs number of residents"):
    units = _units(sp)
    fig, axes = plt.subplots(1, len(units), figsize=(5.6 * len(units), 4), squeeze=False)
    for ax, u in zip(axes[0], units):
        s = sp[sp["UNIT"].astype(str) == u].dropna(subset=["NUM_RESIDENTS"])
        ax.scatter(s["NUM_RESIDENTS"], s["MEAN_STORE_DAY"], color=UNIT_COLOR[u], s=30, edgecolor=SURFACE, linewidth=0.8)
        rho = s["NUM_RESIDENTS"].corr(s["MEAN_STORE_DAY"], method="spearman") if len(s) > 2 else np.nan
        ax.set_title(f"{UNIT_LABEL[u]}   (rank correlation {rho:.2f})", fontsize=10, color=INK2)
        ax.set_xlabel("residents in catchment")
        ax.set_ylabel(f"mean quantity per store-day ({u})")
        ax.set_ylim(bottom=0)
    fig.suptitle(title, x=0.07, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- optional
def intermittency(x: pd.DataFrame) -> pd.DataFrame:
    """Share of zero-sales days per article (higher = more intermittent demand)."""
    return (x.groupby(["UNIT", "ARTICLE_NAME"], observed=True)["IS_ZERO_FILLED"].mean().rename("ZERO_SHARE")
            .reset_index().sort_values("ZERO_SHARE", ascending=False))


def orderable_effect(d: pd.DataFrame) -> pd.DataFrame:
    """Average quantity of real sales on orderable vs non-orderable days (sell-down of remaining stock)."""
    r = d[d["IS_OPEN"] & ~d["IS_ZERO_FILLED"] & ~d["IS_NONPOSITIVE_QTY"]]
    return (r.groupby(["UNIT", "IS_ORDERABLE"], observed=True)["QUANTITY"].agg(["mean", "median", "count"]).reset_index())
