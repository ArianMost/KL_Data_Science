"""Dashboard: Week 2 demand clusters and Week 3 demand forecast (pick the view in the sidebar).

Run:  streamlit run app.py
Data: data/processed/clusters/ (last cell of notebooks/03_clustering_part3.ipynb). Override with CLUSTER_DIR=/path.
      data/processed/forecast/ (last cell of notebooks/08_forecasting_part4.ipynb). Override with FORECAST_DIR=/path.
      data/processed/week4/ (notebooks/10 and 11: local T+3 forecasts and feature importance). Override with LOCAL_DIR=/path.
      The same folder also holds features.parquet and models/*.joblib, which the live view (week 5) loads to predict on demand.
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

from src import forecast_dashboard as FD
from src import drift as DR
from src import live_forecast as LF
from src import local_dashboard as LD

st.set_page_config(page_title="Kaufland demand clusters", layout="wide")
DIR = Path(os.environ.get("CLUSTER_DIR", Path(__file__).parent / "data" / "processed" / "clusters"))
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#8e5bd9", "#d9a21b", "#d6457a", "#4cb5c4", "#7a8a2e", "#9c6b4e", "#5d6b7a"]
HELP = {
    "SEAS_STRENGTH": "monthly swing", "SEAS_COS": "season phase (cos)", "SEAS_SIN": "season phase (sin)",
    "WEEKDAY_AMP": "weekday swing", "NOISE": "daily noise", "TREND": "yearly trend", "ZERO_SHARE": "zero-sales days",
    "PROMO_SHARE": "days on promotion", "PROMO_UPLIFT": "promotion uplift", "SIZE_INDEX": "store size vs chain",
}
ALGOS = {"K-Means": "KMEANS", "Gaussian mixture": "GMM"}
FORECAST_DIR = Path(os.environ.get("FORECAST_DIR", Path(__file__).parent / "data" / "processed" / "forecast"))
LOCAL_DIR = Path(os.environ.get("LOCAL_DIR", Path(__file__).parent / "data" / "processed" / "week4"))
COLORS = {"actual": "#14213D", 2: "#0B6E70", 7: "#BF4A1D", "default": "#8A93A0", "tuned": "#F2A541"}


@st.cache_data(show_spinner=False)
def load(path: str):
    p = Path(path)
    tables = {"Articles": pd.read_parquet(p / "article_clusters.parquet"),
              "Stores": pd.read_parquet(p / "store_clusters.parquet")}
    summary = pd.read_parquet(p / "store_article_summary.parquet")
    meta = json.loads((p / "meta.json").read_text()) if (p / "meta.json").exists() else {}
    return tables, summary, meta


@st.cache_data(show_spinner=False)
def load_forecasts(path: str):
    return FD.load_predictions(path)


@st.cache_data(show_spinner=False)
def load_local(path: str):
    return LD.load_local(path)


def pct(x: float, signed: bool = False) -> str:
    return "n/a" if pd.isna(x) else f"{x * 100:{'+' if signed else ''}.1f}%"


def forecast_view() -> None:
    """Week 3, Part 5: actual sales vs the T+2 and T+7 forecasts of the best advanced model."""
    st.title("Demand forecast: actual vs predicted sales")
    df = load_forecasts(str(FORECAST_DIR))
    if df is None:
        st.error(f"No forecasts in `{FORECAST_DIR}`. Run notebooks/08_forecasting_part4.ipynb first (its last cells save the files).")
        st.stop()
    models = FD.available_models(df)
    articles = list(dict.fromkeys(df["article"]))
    dmin, dmax = df["target_date"].min().date(), df["target_date"].max().date()

    # ---- controls
    st.sidebar.subheader("Forecast controls")
    article = st.sidebar.selectbox("Article", articles)
    model_col = st.sidebar.selectbox("Model shown in the main chart", list(models), format_func=models.get,
                                     help="The final model is the one selected in notebook 08.")
    start, end = st.sidebar.slider("Period", dmin, dmax, (dmin, dmax), format="DD.MM.YYYY")
    excl = st.sidebar.checkbox("Leave out days when all stores were closed", True,
                               help="Same rule as the notebooks: nobody can forecast a holiday closure from sales history.")
    weekly = st.sidebar.checkbox("Show weekly sums in the chart", False, help="Smoother to read. WMAPE and BIAS are always computed on daily values.")
    st.caption("Test period = business year 01.03.2025 to 28.02.2026. T+2 = forecast made 2 days before, T+7 = 7 days before. "
               "WMAPE: total error as a share of total sales (lower is better). BIAS: 0 = balanced, below 0 = forecast too low.")

    # ---- headline numbers
    unit = "pieces" if article.endswith("St.") else "kg"
    cols = st.columns(4)
    scores = {}
    for h in (2, 7):
        d = FD.select(df, article, h, start, end, excl)
        scores[h] = {m: FD.score(d, m) for m in models}
    for i, h in enumerate((2, 7)):
        s, b = scores[h][model_col], scores[h]["forecast_baseline"]
        cols[2 * i].metric(f"WMAPE T+{h}", pct(s["wmape"]), delta=f"{(s['wmape'] - b['wmape']) * 100:+.1f} pts vs best baseline",
                           delta_color="inverse", help="Negative delta = better than the best baseline.")
        ratio = FD.forecast_ratio(s["bias"]) if pd.notna(s["bias"]) else np.nan
        cols[2 * i + 1].metric(f"BIAS T+{h}", pct(s["bias"], True),
                               delta=None if pd.isna(ratio) else f"forecast = {ratio * 100:.0f}% of actual", delta_color="off")
    if any(abs(scores[h][model_col]["bias"]) > 0.10 for h in (2, 7) if pd.notna(scores[h][model_col]["bias"])):
        st.warning("BIAS beyond ±10%: this model systematically under- or over-forecasts here, whatever its WMAPE says.")

    # ---- main chart
    d2, d7 = (FD.select(df, article, h, start, end, False) for h in (2, 7))
    act = d2.set_index("target_date")["target"].combine_first(d7.set_index("target_date")["target"])
    series = {"Actual": act, "Forecast T+2": d2.set_index("target_date")[model_col], "Forecast T+7": d7.set_index("target_date")[model_col]}
    if weekly:
        series = {k: v.resample("W-MON", closed="left", label="left").sum(min_count=1) for k, v in series.items()}
    fig = go.Figure()
    for name, color in (("Actual", COLORS["actual"]), ("Forecast T+2", COLORS[2]), ("Forecast T+7", COLORS[7])):
        fig.add_trace(go.Scatter(x=series[name].index, y=series[name].values, name=name, mode="lines",
                                 line=dict(color=color, width=2.5 if name == "Actual" else 1.6)))
    fig.update_layout(height=430, template="plotly_white", margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified",
                      yaxis_title=f"Sales per {'week' if weekly else 'day'} ({unit})", legend=dict(orientation="h", y=-0.12),
                      title=f"{article}: actual vs {models[model_col].lower()}")
    st.plotly_chart(fig)

    tab_models, tab_tuning, tab_months, tab_data = st.tabs(["Compare models", "Default vs tuned", "Error by month", "Data and download"])
    with tab_models:
        mt = FD.metrics_table(df, article, start, end, excl)
        st.dataframe(mt.style.format({c: "{:.1%}" for c in mt.columns if "WMAPE" in c} | {c: "{:+.1%}" for c in mt.columns if "BIAS" in c}),
                     hide_index=True)
        best = mt.loc[mt["WMAPE T+7"].idxmin(), "Model"] if mt["WMAPE T+7"].notna().any() else "n/a"
        st.caption(f"Lowest WMAPE at T+7 for this article and period: **{best}**. Check its BIAS before trusting it: "
                   "a low WMAPE can come from forecasting the typical day and missing every spike.")
    with tab_tuning:
        if "forecast_tuned" not in models:
            st.info("No tuned predictions found (advanced_all_variants.parquet with variant `hgb_tuned`).")
        else:
            h = st.radio("Horizon", [2, 7], horizontal=True, format_func=lambda x: f"T+{x}")
            d = FD.select(df, article, h, start, end, False)
            f2 = go.Figure()
            f2.add_trace(go.Scatter(x=d["target_date"], y=d["target"], name="Actual", line=dict(color=COLORS["actual"], width=2.5)))
            f2.add_trace(go.Scatter(x=d["target_date"], y=d["forecast_gbm_default"], name="Default", line=dict(color=COLORS["default"], width=1.6)))
            f2.add_trace(go.Scatter(x=d["target_date"], y=d["forecast_tuned"], name="Tuned", line=dict(color=COLORS["tuned"], width=1.8)))
            f2.update_layout(height=380, template="plotly_white", margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                             yaxis_title=f"Sales per day ({unit})", legend=dict(orientation="h", y=-0.15))
            st.plotly_chart(f2)
            e = FD.select(df, article, h, start, end, excl)
            sd, st_ = FD.score(e, "forecast_gbm_default"), FD.score(e, "forecast_tuned")
            c1, c2, c3 = st.columns(3)
            c1.metric("WMAPE default", pct(sd["wmape"]))
            c2.metric("WMAPE tuned", pct(st_["wmape"]), delta=f"{(st_['wmape'] - sd['wmape']) * 100:+.1f} pts", delta_color="inverse")
            c3.metric("BIAS default / tuned", f"{pct(sd['bias'], True)} / {pct(st_['bias'], True)}")
            st.caption("Tuned = settings found by random search with expanding-window validation on the training years only.")
    with tab_months:
        h = st.radio("Horizon ", [2, 7], horizontal=True, format_func=lambda x: f"T+{x}", key="mh")
        d = FD.select(df, article, h, start, end, excl)
        mw = FD.monthly_wmape(d, model_col)
        bar = px.bar(x=mw.index, y=mw.values, labels={"x": "", "y": "WMAPE"})
        bar.update_traces(marker_color=COLORS[h])
        bar.update_layout(height=320, template="plotly_white", margin=dict(l=10, r=10, t=10, b=10), yaxis_tickformat=".0%")
        st.plotly_chart(bar)
        st.caption("Months with a high bar are where promotions or one-off days are missed. Look at those months in the main chart.")
    with tab_data:
        out = FD.export_frame(df, article, model_col, start, end)
        st.dataframe(out, hide_index=True)
        st.download_button("Download this forecast (.csv)", out.to_csv(index=False).encode("utf-8"),
                           file_name=f"forecast_{article.split()[0].lower()}_{model_col.replace('forecast_', '')}.csv", mime="text/csv")


def local_view() -> None:
    """Week 4, Part 4: actual sales vs the T+3 forecast of the local model of one store and article."""
    st.title("Store-article forecast: actual vs T+3 prediction")
    loaded = load_local(str(LOCAL_DIR))
    if loaded is None:
        st.error(f"No local forecasts in `{LOCAL_DIR}`. Run notebooks/10_local_forecasting_part2.ipynb "
                 "(and 11 for the feature importance) first.")
        st.stop()
    p, imp = loaded
    options = LD.stores_by_article(p)

    st.sidebar.subheader("Local forecast controls")
    article = st.sidebar.selectbox("Article ", list(options))
    store = st.sidebar.selectbox("Store", options[article])
    dmin, dmax = p["target_date"].min().date(), p["target_date"].max().date()
    start, end = st.sidebar.slider("Period ", dmin, dmax, (dmin, dmax), format="DD.MM.YYYY")
    full = LD.select(p, store, article, open_only=False)
    new_store = bool(full["cold_start_phase"].fillna(False).any())
    skip = st.sidebar.checkbox("Leave out the first 4 weeks of this store", False, disabled=not new_store,
                               help="Only for a store that opened shortly before the test year (store 2250).") if new_store else False
    weekly = st.sidebar.checkbox("Show weekly sums in the chart ", False, help="WMAPE and BIAS are always computed on daily values.")
    show_base = st.sidebar.checkbox("Show the baseline in the chart", False)
    glob = LD.has_global(p)
    use_glob = st.sidebar.checkbox("Compare with the global model", True,
                                   help="One model trained on all stores and articles together (Bonus). Needs global_t3_predictions.parquet.") if glob else False
    model_name = full["model"].iloc[0] if len(full) else "n/a"

    st.caption("Test period = business year 01.03.2025 to 28.02.2026. T+3 = forecast made 3 days before the target day. "
               "WMAPE and BIAS count open days only: closed stores and articles not offered are left out. "
               "WMAPE: total error as a share of total sales (lower is better). BIAS: 0 = balanced, above 0 = forecast too high.")
    st.markdown(f"**Model:** {model_name}" + (f" · **Global model:** {full['model_global'].dropna().iloc[0]}" if use_glob and full["model_global"].notna().any() else ""))
    if new_store:
        st.info("This store opened shortly before the test year, so it has no history of its own. "
                "Its model is trained on the same article in the other stores, on relative numbers (see Part 2).")

    d = LD.select(p, store, article, start, end, True, skip)
    unit = "pieces" if article.endswith("St.") else "kg"
    sm, sb = LD.score(d, "forecast"), LD.score(d, "baseline")
    sg = LD.score(d, "forecast_global") if use_glob else None
    c = st.columns(5 if use_glob else 4)
    c[0].metric("WMAPE T+3", pct(sm["wmape"]), delta=None if pd.isna(sm["wmape"]) else f"{(sm['wmape'] - sb['wmape']) * 100:+.1f} pts vs baseline",
                delta_color="inverse", help="Negative delta = better than the baseline of this series.")
    c[1].metric("BIAS T+3", pct(sm["bias"], True),
                delta=None if pd.isna(sm["bias"]) else f"forecast = {LD.forecast_ratio(sm['bias']) * 100:.0f}% of actual", delta_color="off")
    c[2].metric("Baseline WMAPE", pct(sb["wmape"]))
    c[3].metric("Open days scored", f"{len(d)}")
    if use_glob:
        c[4].metric("WMAPE global model", pct(sg["wmape"]), delta=f"{(sg['wmape'] - sm['wmape']) * 100:+.1f} pts vs local model", delta_color="inverse",
                    help="Negative delta = the global model is better than the local model of this series. BIAS global: " + pct(sg["bias"], True))
    if pd.notna(sm["bias"]) and abs(sm["bias"]) > 0.10:
        st.warning("BIAS beyond ±10%: the model systematically over- or under-forecasts here, whatever its WMAPE says.")
    if d.empty:
        st.warning("No open days in this period.")
        st.stop()

    # ---- main chart: closed days are left as gaps, not drawn as zero sales
    w = LD.select(p, store, article, start, end, False, False).set_index("target_date")
    sh = w["status"] != "open"
    series = {"Actual": w["actual"].mask(sh), "Forecast T+3": w["forecast"].mask(sh)}
    if use_glob:
        series["Global forecast T+3"] = w["forecast_global"].mask(sh)
    if show_base:
        series["Baseline"] = w["baseline"].mask(sh)
    if weekly:
        series = {k: v.resample("W-MON", closed="left", label="left").sum(min_count=1) for k, v in series.items()}
    colors = {"Actual": COLORS["actual"], "Forecast T+3": COLORS[2], "Global forecast T+3": COLORS[7], "Baseline": COLORS["default"]}
    fig = go.Figure()
    for name, ser in series.items():
        fig.add_trace(go.Scatter(x=ser.index, y=ser.values, name=name, mode="lines",
                                 line=dict(color=colors[name], width=2.5 if name == "Actual" else 1.6)))
    fig.update_layout(height=430, template="plotly_white", margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified",
                      yaxis_title=f"Sales per {'week' if weekly else 'day'} ({unit})", legend=dict(orientation="h", y=-0.12),
                      title=f"Store {store}, {article}: actual vs T+3 forecast" + (" (local and global model)" if use_glob else ""))
    st.plotly_chart(fig)
    n_shut = int(sh.sum())
    if n_shut:
        st.caption(f"{n_shut} day(s) in this period were closed or not offered: shown as gaps, forecast 0, not scored.")

    tab_names = ["What drives the forecast", "Error by month", "Data and download"] + (["Local vs global model"] if glob else [])
    tabs = st.tabs(tab_names)
    tab_imp, tab_months, tab_data = tabs[:3]
    with tab_imp:
        top = LD.importance(imp, store, article)
        if top.empty:
            st.info("No feature importance found. Run notebooks/11_local_forecasting_part3.ipynb (Step 6) to create it.")
        else:
            top = top.iloc[::-1]
            bar = go.Figure(go.Bar(x=top["mean_abs_shap"], y=top["feature"], orientation="h", marker_color=COLORS[2],
                                   customdata=top[["typical_factor", "group"]].values,
                                   hovertemplate="%{y}<br>typical factor x%{customdata[0]:.2f}<br>%{customdata[1]}<extra></extra>"))
            bar.update_layout(height=420, template="plotly_white", margin=dict(l=10, r=10, t=10, b=10),
                              xaxis_title="mean |SHAP| on the log scale (test year)")
            st.plotly_chart(bar)
            g = LD.group_shares(imp, store, article)
            st.caption("Groups, share of the total effect: " + ", ".join(f"{k} {v:.0%}" for k, v in g.items()) + ".")
            st.caption("Reading: the model works on a log scale, so a typical factor of 1.70 means this feature changes the forecast by about "
                       "a factor 1.7 on an average day. Correlated features share their credit, so read the groups more than the exact order. "
                       "This explains the model, not the cause of sales."
                       + (" For the new store the features are relative numbers (for example the lag divided by the recent level)." if new_store else ""))
    with tab_months:
        mw = LD.monthly_wmape(d)
        mb = px.bar(x=mw.index, y=mw.values, labels={"x": "", "y": "WMAPE"})
        mb.update_traces(marker_color=COLORS[2])
        mb.update_layout(height=320, template="plotly_white", margin=dict(l=10, r=10, t=10, b=10), yaxis_tickformat=".0%")
        st.plotly_chart(mb)
        st.caption("Months with a high bar are where promotions or one-off days (holiday eves) are missed.")
    with tab_data:
        out = LD.export_frame(p, store, article, start, end)
        st.dataframe(out, hide_index=True)
        st.download_button("Download actuals and T+3 forecasts (.csv)", out.to_csv(index=False).encode("utf-8"),
                           file_name=f"local_t3_{store}_{article.split()[0].lower()}.csv", mime="text/csv")

    if glob:
        with tabs[3]:
            cmp = LD.compare_table(p, start, end, skip)
            cmp["series"] = cmp["store"] + " | " + cmp["article"].str.split().str[0]
            gb = go.Figure()
            gb.add_trace(go.Bar(name="Baseline", x=cmp["series"], y=cmp["baseline WMAPE"], marker_color=COLORS["default"]))
            gb.add_trace(go.Bar(name="Local model", x=cmp["series"], y=cmp["local WMAPE"], marker_color=COLORS[2]))
            gb.add_trace(go.Bar(name="Global model", x=cmp["series"], y=cmp["global WMAPE"], marker_color=COLORS[7]))
            gb.update_layout(barmode="group", height=380, template="plotly_white", margin=dict(l=10, r=10, t=10, b=10),
                             yaxis_tickformat=".0%", yaxis_title="WMAPE (lower is better)", legend=dict(orientation="h", y=-0.3))
            st.plotly_chart(gb)
            better = int((cmp["global minus local (points)"] < 0).sum())
            st.caption(f"The global model has the lower WMAPE in {better} of {len(cmp)} series for the selected period. "
                       "Store 2250 is not in the training data of the global model; the local column for it is the pooled relative model. "
                       "Check the BIAS columns before choosing: a lower WMAPE is not worth a biased forecast.")
            show = cmp.drop(columns="series")
            st.dataframe(show.style.format({c: "{:.1%}" for c in show.columns if "WMAPE" in c and "points" not in c}
                                           | {c: "{:+.1%}" for c in show.columns if "BIAS" in c} | {"global minus local (points)": "{:+.1f}"}),
                         hide_index=True)


@st.cache_data(show_spinner=False)
def load_live_inputs(path: str):
    return LF.load_inputs(path)


@st.cache_resource(show_spinner=False)
def load_model(path: str):
    import joblib
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def saved_predictions(path: str):
    f = Path(path) / LD.PRED_FILE
    if not f.exists():
        return None
    q = pd.read_parquet(f, columns=["store", "article", "target_date", "forecast"])
    return q.assign(store=q["store"].astype(str), target_date=pd.to_datetime(q["target_date"]))


@st.cache_data(show_spinner="Predicting...")
def live_predict(path: str, store: str, article: str, start: str, end: str) -> pd.DataFrame:
    """Load the saved model of the series and forecast the period now (cached per selection, models cached once)."""
    feats, meta, base = load_live_inputs(path)
    mp = LF.model_path(path, store, article)
    fit = load_model(str(mp))
    G = feats[(feats["store"] == store) & (feats["article"] == article)]
    return LF.live_table(fit, LF.is_pooled(mp), G, start, end, base)


@st.cache_data(show_spinner="Checking for drift...")
def live_drift(path: str, store: str, article: str, start: str, end: str, t0: str, t1: str):
    """Drift of the inputs in [start, end] against the same days a year earlier, calibrated on the normal variation of the series
    (validation year against the year before), plus a timeline over the whole test year."""
    feats, meta, _ = load_live_inputs(path)
    G = feats[(feats["store"] == store) & (feats["article"] == article)]
    cols = [c for c in G.columns if c not in ("y", "target_date", "store", "article")]
    val_end = pd.Timestamp(meta["test_start"]) - pd.Timedelta(days=1)
    val_start = meta.get("val_start", val_end - pd.Timedelta(days=364))
    base = DR.calibrate(G, cols, val_start, val_end)
    return DR.check(G, cols, start, end, baseline=base), DR.timeline(G, cols, t0, t1, baseline=base), base


DRIFT_WORDS = {"stable": "within the normal range", "moderate": "above the normal range", "major": "far above the normal range"}


def drift_banner(res: dict, start, end) -> None:
    """One visible line above the metrics: normal (green), above normal (amber), far above normal (red)."""
    s = res["summary"]
    if s["status"] == "unknown" or res["n_cur"] < DR.MIN_ROWS:
        st.info(f"Drift check: not enough open days in the selected period ({res['n_cur']}) or no calibration for this series; pick at least 3 months of a series with two years of history.")
        return
    text = (f"**Input drift: {DRIFT_WORDS[s['status']]}.** The inputs moved by {s['median_size']:.0%} of their usual level against the same days a year earlier, "
            f"{s['ratio']:.1f} times the normal year-on-year shift of this series (normal range: up to {s['normal_max']:.0%}). "
            f"{s['share_flagged']:.0%} of the {s['n_features']} monitored features are individually flagged; sales themselves moved by {s['target_size']:.0%}.")
    {"stable": st.success, "moderate": st.warning, "major": st.error}[s["status"]](text)


def live_view() -> None:
    """Week 5, Part 1: the saved Week 4 models predict on demand for the chosen store, article and period."""
    st.title("Live forecast: the saved model predicts on demand")
    loaded = load_live_inputs(str(LOCAL_DIR))
    if loaded is None:
        st.error(f"No Part 1 files in `{LOCAL_DIR}` (features.parquet, selected_features.json). Run notebooks/09 and 10 first.")
        st.stop()
    feats, meta, _ = loaded
    options = LF.available_series(LOCAL_DIR, feats)
    if not options:
        st.error(f"No saved models in `{LOCAL_DIR / 'models'}`. Run notebooks/10_local_forecasting_part2.ipynb first.")
        st.stop()

    st.sidebar.subheader("Live forecast controls")
    article = st.sidebar.selectbox("Article  ", list(options))
    store = st.sidebar.selectbox("Store ", options[article])
    t0, t1 = pd.Timestamp(meta["test_start"]).date(), pd.Timestamp(meta["test_end"]).date()
    start, end = st.sidebar.slider("Days to predict", t0, t1, (t0, t1), format="DD.MM.YYYY")
    show_base = st.sidebar.checkbox("Show the baseline in the chart  ", False)
    weekly = st.sidebar.checkbox("Show weekly sums in the chart  ", False, help="WMAPE and BIAS are always computed on daily values.")

    mp = LF.model_path(LOCAL_DIR, store, article)
    info = LF.describe_fit(load_model(str(mp)), mp)
    d_all = live_predict(str(LOCAL_DIR), store, article, str(start), str(end))
    unit = "pieces" if article.endswith("St.") else "kg"
    new_store = LF.is_pooled(mp)

    st.caption(f"Model file `{info['file']}`: {info['kind']}, {info['n_features']} features, trained on {info['train_rows']:,} days up to "
               f"{info['train_end']:%d.%m.%Y}. Every day shown is after that, so none of it was seen in training. "
               "The forecast for day t+3 is computed when you change a control, from the features known on day t "
               "(promotions and prices of the target day are assumed known by then).")
    if new_store:
        st.info("This store opened shortly before the test year, so it has no history of its own. Its model is trained on the same article in other stores, on relative numbers.")
    d = LD.select(d_all, store, article, None, None, True, False)
    sm, sb = LD.score(d, "forecast"), LD.score(d, "baseline")
    c = st.columns(4)
    c[0].metric("WMAPE T+3", pct(sm["wmape"]), delta=None if pd.isna(sb["wmape"]) or pd.isna(sm["wmape"]) else f"{(sm['wmape'] - sb['wmape']) * 100:+.1f} pts vs baseline",
                delta_color="inverse", help="Computed live on the selected days, open days only. Negative delta = better than the baseline.")
    c[1].metric("BIAS T+3", pct(sm["bias"], True), delta=None if pd.isna(sm["bias"]) else f"forecast = {LD.forecast_ratio(sm['bias']) * 100:.0f}% of actual", delta_color="off")
    c[2].metric("Baseline WMAPE", pct(sb["wmape"]))
    c[3].metric("Open days scored", f"{len(d)}")
    if pd.notna(sm["bias"]) and abs(sm["bias"]) > 0.10:
        st.warning("BIAS beyond ±10%: the model systematically over- or under-forecasts on these days.")
    if d.empty:
        st.warning("No open days in this period.")
        st.stop()

    drift_res, drift_tl, drift_base = live_drift(str(LOCAL_DIR), store, article, str(start), str(end), str(t0), str(t1))
    drift_banner(drift_res, start, end)

    w = d_all.set_index("target_date")
    shut = w["status"] != "open"
    series = {"Actual": w["actual"].mask(shut), "Predicted T+3": w["forecast"].mask(shut)}
    if show_base:
        series["Baseline"] = w["baseline"].mask(shut)
    if weekly:
        series = {k: v.resample("W-MON", closed="left", label="left").sum(min_count=1) for k, v in series.items()}
    colors = {"Actual": COLORS["actual"], "Predicted T+3": COLORS[2], "Baseline": COLORS["default"]}
    fig = go.Figure()
    for name, ser in series.items():
        fig.add_trace(go.Scatter(x=ser.index, y=ser.values, name=name, mode="lines",
                                 line=dict(color=colors[name], width=2.5 if name == "Actual" else 1.6)))
    fig.update_layout(height=430, template="plotly_white", margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified",
                      yaxis_title=f"Sales per {'week' if weekly else 'day'} ({unit})", legend=dict(orientation="h", y=-0.12),
                      title=f"Store {store}, {article}: predicted vs actual sales")
    st.plotly_chart(fig)
    if int(shut.sum()):
        st.caption(f"{int(shut.sum())} day(s) were closed or not offered: shown as gaps, forecast 0, not scored.")

    gap = LF.agreement(d_all, saved_predictions(str(LOCAL_DIR)))
    if gap is not None:
        st.caption(f"Check: the live forecast differs from the forecast saved by notebook 10 by at most {gap:.2g} {unit} per day"
                   + (" (same model, same features)." if gap < 1e-6 else " (not identical: the model file or the feature file was changed after notebook 10 ran)."))
    out = LD.export_frame(d_all, store, article)
    tab_drift, tab_data = st.tabs(["Drift monitor", "Data and download"])
    with tab_drift:
        s = drift_res["summary"]
        t = drift_res["table"]
        ok = t[t["size"].notna()].head(15).iloc[::-1]
        if ok.empty:
            st.info("Not enough data in the selected period or in the same days a year earlier to test the features.")
        else:
            colr = ok["level"].map({"major": COLORS[7], "moderate": COLORS["tuned"], "stable": COLORS["default"]})
            bar = go.Figure(go.Bar(x=ok["size"], y=ok["feature"], orientation="h", marker_color=colr, customdata=ok[["group", "mean_ref", "mean_cur", "p_value"]].values,
                                   hovertemplate="%{y}<br>shift %{x:.0%}<br>%{customdata[0]}<br>mean then %{customdata[1]:.2f}, now %{customdata[2]:.2f}<br>p = %{customdata[3]:.3g}<extra></extra>"))
            bar.add_vline(x=DR.SIZE_MODERATE, line_dash="dot", line_color=COLORS["default"])
            bar.add_vline(x=DR.SIZE_MAJOR, line_dash="dot", line_color=COLORS[7])
            bar.update_layout(height=430, template="plotly_white", margin=dict(l=10, r=10, t=30, b=10), xaxis_title="Shift against the same days a year earlier, as a share of the usual level (dotted: 10% moderate, 25% major)", xaxis_tickformat=".0%",
                              title="The 15 monitored features that moved most. Grey = not flagged, amber = moved 10 to 25%, red = more than 25%")
            st.plotly_chart(bar)
            st.caption("Groups, share of features flagged: " + ", ".join(f"{k} {v:.0%}" for k, v in s["by_group"].items()) + ". "
                       "Lags and rolling means move together, so a level shift flags many of them at once: read the groups, not the count of features.")
        tl = drift_tl[drift_tl["median_size"].notna()]
        if not tl.empty:
            tfig = go.Figure(go.Bar(x=tl["window_end"], y=tl["median_size"], marker_color=tl["status"].map({"major": COLORS[7], "moderate": COLORS["tuned"], "stable": COLORS[2], "unknown": COLORS["default"]}),
                                    hovertemplate="90 days up to %{x|%d.%m.%Y}<br>median shift %{y:.0%} of the usual level<extra></extra>"))
            if drift_base is not None:
                tfig.add_hline(y=drift_base["max"], line_dash="dot", line_color=COLORS["tuned"], annotation_text="normal range ends")
                tfig.add_hline(y=drift_base["max"] * DR.MAJOR_FACTOR, line_dash="dot", line_color=COLORS[7], annotation_text="far above normal")
            tfig.update_layout(height=280, template="plotly_white", margin=dict(l=10, r=10, t=30, b=10), yaxis_tickformat=".0%", yaxis_title="median shift",
                               title="Over the whole test year: the 90 days up to each month end against the same days a year earlier")
            st.plotly_chart(tfig)
        st.caption("Reference = the same calendar days one year earlier, so the season does not count as drift. A feature is flagged when its distribution moved by at least 10% of its usual level (percentage points for flags) "
                   "and a two-sample test (Kolmogorov-Smirnov, or chi-square for flags) is significant at 1%. Between two years these inputs always differ by 10 to 40%, so the dataset verdict "
                   "compares the median shift with this series' normal range: the same measure in the validation year against the year before. Above its highest value = above normal, "
                   "above 1.5 times it = far above normal. Drift is a warning about the inputs, not proof that the forecast got worse: compare with the error in the chart above.")
        with st.expander("Table of all monitored features"):
            st.dataframe(t.drop(columns=["test"]).round(3), hide_index=True)
    with tab_data:
        st.dataframe(out, hide_index=True)
        st.download_button("Download the selected data (.csv)", out.to_csv(index=False).encode("utf-8"),
                           file_name=f"live_t3_{store}_{article.split()[0].lower()}_{start:%Y%m%d}_{end:%Y%m%d}.csv", mime="text/csv")


page = st.sidebar.radio("View", ["Demand clusters (week 2)", "Demand forecast (week 3)", "Store-article forecast T+3 (week 4)",
                                 "Live forecast (week 5)"])
if page.startswith("Live forecast"):
    live_view()
    st.stop()
if page.startswith("Store-article"):
    local_view()
    st.stop()
if page.startswith("Demand forecast"):
    forecast_view()
    st.stop()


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