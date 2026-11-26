# Kaufland Czech Republic: fruit and vegetable demand forecasting

A five-week data science project on daily sales of fresh fruit and vegetables in Kaufland Czech stores. It goes from raw tables to a monitored forecasting service: data consolidation, clustering, aggregated and store-level forecasting, a live dashboard, drift detection, a retraining plan and a crisis simulation.

Team: KA, Linh, Arian, Aymene.

## Contents

1. [Results at a glance](#results-at-a-glance)
2. [Repository layout](#repository-layout)
3. [Setup](#setup)
4. [Data](#data)
5. [How to run](#how-to-run)
6. [The five weeks](#the-five-weeks)
7. [Week 5 in detail](#week-5-in-detail)
8. [Metrics and conventions](#metrics-and-conventions)
9. [MLflow](#mlflow)
10. [Dashboard](#dashboard)
11. [Tests](#tests)
12. [Limitations](#limitations)

## Results at a glance

Week 5 results, from `notebooks/15_week5_drift_backtesting_crisis.ipynb`. WMAPE is the forecast error (lower is better). BIAS is the systematic over- or under-forecast (0 is balanced, the limit is ±10%). Both are explained in [Metrics and conventions](#metrics-and-conventions).

| Question | Answer |
|---|---|
| Does drift predict the forecast error? | No. Spearman correlation of the drift score with WMAPE is −0.19 and with BIAS +0.05 over 156 series-months. A drift flag means "look", not "retrain". |
| How often to retrain, on how much history? | Weekly, on all history (expanding window). On the test year, for the 3 hardest series: WMAPE 34.7% against 37.4% for the static model, BIAS +5.4% against +7.8%. Monthly is within noise (0.2 points). Windows shorter than a year were clearly worse. |
| What happens in a crisis year? | The unchanged models fall to WMAPE 38.7% and BIAS −11.5% (scoring window). Weekly retraining gives 35.6% and −7.9%. It recovers part of the loss, but the models still under-forecast and 4 of 13 series stay beyond ±10% BIAS. |

Read these as rough signals: one test year, one crisis year of unknown cause, and Part 3 uses only the 3 hardest series. See [Limitations](#limitations).

## Repository layout

```
.
├── app.py                 Streamlit dashboard (all weeks, one app)
├── Makefile               Every command of the project (make help)
├── pyproject.toml         Dependencies, split into extras: notebook, ml, app, dev
├── notebooks/             One notebook per part, numbered in the order of the work
├── src/                   Reusable code that the notebooks and the app import
├── tests/                 pytest tests on synthetic data
├── data/
│   ├── raw/               The 7 original tables (not in the repository)
│   ├── processed/         Consolidated dataset and the outputs of each week
│   └── crisis/            Week 5 Bonus: new raw tables and the dataset built from them
└── mlruns/                MLflow store (SQLite)
```

Key modules in `src/`:

| Module | What it does |
|---|---|
| `build_dataset.py`, `audit.py` | Week 1: join and clean the 7 tables into `consolidated.parquet`, and audit helpers that print aggregates only |
| `plots.py` | Shared plotting helpers |
| `local_forecasting.py` | Week 4: features and models per store and article, T+3 |
| `live_forecast.py` | Week 5, Part 1: loads the saved models and predicts on demand for the dashboard |
| `drift.py` | Week 5, Part 2: drift monitor calibrated on each series' own normal range |
| `backtesting.py` | Week 5, Part 3: leak-free replay of retraining strategies |
| `crisis_check.py`, `crisis_build.py` | Week 5 Bonus: structure check of the new raw tables, and the Week 1 pipeline applied to them |
| `crisis.py`, `crisis_decay.py` | Week 5 Bonus: features for the crisis year, scoring of the unchanged models, drift on the crisis year |
| `crisis_mitigation.py`, `crisis_mitigate.py` | Week 5 Bonus: candidate repairs, the choice rule, per-series results, bootstrap |

## Setup

Requirements: Python 3 and `make`. The commands below create a local virtual environment in `.venv`.

```bash
make install        # venv, the project and Jupyter (registers the kernel "Python (kaufland)")
make install-ml     # scikit-learn, MLflow, SHAP and the other ML libraries
make install-app    # Streamlit and Plotly
make install-dev    # pytest and ruff
```

Select the kernel "Python (kaufland)" when you open a notebook. Run everything from the repository root.

## Data

The data is provided by the course and is not part of the repository. It consists of 7 parquet tables: `articles`, `lifecycle`, `opening_times`, `prices`, `promotions`, `sales` and `stores`.

```bash
make download DATA_URL=<link from the course>   # downloads into data/raw
make check-data                                 # checks that all 7 files exist
make data                                       # builds data/processed/consolidated.parquet
```

For the Week 5 Bonus, put the five new raw tables (`lifecycle`, `opening_times`, `prices`, `promotions`, `sales`) into `data/crisis/raw`. The original data is never overwritten: everything for the crisis year goes to `data/crisis/processed`.

## How to run

```bash
make help            # list all commands
make notebook        # start JupyterLab on notebooks/
make app             # start the Streamlit dashboard
make test            # run the tests
make lint            # ruff check on src
make format          # ruff format on src
make clean           # remove caches
```

Week 5 Bonus pipeline (also available as steps inside the notebook):

```bash
make crisis-check                       # compare the new raw tables with the original ones
make crisis-data                        # build data/crisis/processed/consolidated.parquet
make crisis-report                      # report on the built dataset, without rebuilding
make crisis-decay                       # drift and decay of the unchanged Week 4 models
make crisis-mitigate                    # candidate repairs (takes a while: many refits)
make crisis-mitigate ARGS=--reuse       # reuse the saved candidate tables, redo the choice and the evaluation
```

Run the notebooks in order. Each notebook says in its first cell what it reads and writes. The dashboard reads the outputs of the notebooks, so run the notebook of a view before you open that view.

## The five weeks

| Week | Topic | Notebooks | Output read by the app |
|---|---|---|---|
| 1 | Market research, audit of the 7 tables, consolidation, EDA | `01_eda_and_data_prep` | `data/processed/consolidated.parquet` |
| 2 | Clustering of articles and stores: K-Means baseline, then a Gaussian mixture model | clustering notebooks, parts 1 to 3 | `data/processed/clusters/` |
| 3 | Aggregated forecasting per article for T+2 and T+7: metrics, baselines, linear regression, gradient boosting, MLflow | `05` to `08` | `data/processed/forecast/` |
| 4 | Store-article forecasting for T+3 with exogenous features: feature selection, local models, SHAP explanations, global-model bonus | `09` to `12` | `data/processed/week4/` |
| 5 | Deployment and monitoring: live dashboard, drift detection, backtesting, crisis simulation | `15` | `data/processed/week5/` and `data/crisis/processed/` |

Notebooks `13_backtesting_part3` and `14_drift_part2` are the earlier separate drafts of Week 5 Part 3 and Part 2. They are superseded by `15` and kept only for reference.

Week 3 and 4 use WMAPE and BIAS against a naive baseline. A model counts only if it beats the baseline of its series.

## Week 5 in detail

All of Week 5 Parts 2 and 3 and the Bonus are in one notebook, `notebooks/15_week5_drift_backtesting_crisis.ipynb`. It has insight cells after each step and conclusions at the end of each part. Part 1 is the Streamlit view in `app.py`.

### Part 1: live forecast view

The view **Live forecast (week 5)** in the sidebar of `app.py` loads the saved Week 4 models and predicts T+3 on demand for the chosen article, store and period. It shows predicted against actual sales, WMAPE and BIAS for the selected days (open days only), and a CSV download. Under the metrics, a banner shows the result of the drift check for the selected period: green (within the normal range), amber (above) or red (far above). A "Drift monitor" tab at the bottom lists the moved features and a timeline. The drift check needs at least 3 months of a series with two years of history.

### Part 2: drift detection

- **Reference:** the same calendar days one year earlier, so the season is not counted as drift. 90-day windows.
- **Features:** 30 of the 46 model features are monitored.
- **A feature drifts** when its shift is at least 0.10 in size (Wasserstein distance divided by the mean of the reference year; total variation for flags) **and** the test is significant at p < 0.01 (Kolmogorov-Smirnov; chi-square for flags). The size rule matters because with a lot of data even tiny shifts are significant.
- **Series verdict:** the median shift is compared with the series' own normal range, measured on the validation year against the year before. Above it is "above normal", above 1.5 times it is "far above normal". Severity is reported as a multiple of the normal shift.
- **Why calibrated:** fixed thresholds do not work on this data. The population stability index flagged about 90% of real months in which nothing had changed, and a fixed 10% rule flagged every year pair.
- **Checks:** on 390 random splits without change the verdict was stable in 99.5%. A sales level multiplied by 2 is caught in 64% of the test-year windows; shifts of 30% or less are not reliably detected.
- **Limit:** it looks back 90 days, so it reacts with a delay.

### Part 3: backtesting and retraining

- **Replay:** a leak-free loop in `src/backtesting.py`. At every refit date the model is trained only on what was known then. A static backtest reproduces the saved Week 4 forecasts exactly (checked in the notebook).
- **Series:** one per article, the one with the highest test-year WMAPE in Week 4: 1900 Oranges, 2350 Bananas, 3050 Watermelons. These are the harder cases, not typical ones.
- **Strategies:** 13 (static, plus refit every 7, 30 or 90 days on 90, 180 or 365 days or on all history).
- **Choice rule, fixed before the test year:** among strategies with |BIAS| ≤ 10% on the validation year, take those within 0.5 points of the best WMAPE and pick the cheapest (fewest refits per year).
- **Result:** expanding window, refit every 7 days, all history. The validation and test rankings of the 13 strategies correlate at 0.96.

### Bonus: crisis simulation

- **New data:** the year after ours, 01.03.2026 to 28.02.2027, with no overlap with the original data. The cause of the change is unknown.
- **Decay:** the saved Week 4 models score the new year unchanged. 13 of the 15 series can be scored; two series of store 2250 have no sales in the crisis year.
- **Drift:** the monitor from Part 2, applied to the crisis year.
- **Repair candidates:** recalibration of the level from recent errors, retraining on all history known so far, both together, and (round 2, exploratory) recency weights and a damped recalibration.
- **Proof:** the first 91 days of the new year (13 whole weeks) choose the repair with the Part 3 rule. The remaining days score it. Round 2 was designed after seeing round 1, so its gains are optimistic and reported separately. A weekly block bootstrap gives an interval for the gain.
- **Result:** the repair chosen beforehand is weekly retraining on all history (see [Results at a glance](#results-at-a-glance)).

## Metrics and conventions

- **WMAPE** = Σ|actual − forecast| ÷ Σ actual. Lower is better.
- **BIAS** = Σ(forecast − actual) ÷ Σ(forecast + actual). 0 is balanced, positive means over-forecast, negative means under-forecast. Alert limit: ±10%.
- **Pooled** values sum errors and sales over the series first, so large series weigh more.
- Metrics are computed on **open days** only. Closed or not-offered days are shown as gaps and not scored.
- **Horizon:** T+3 in Weeks 4 and 5. Day t+3 is forecast from the features known on day t.
- **Model:** histogram gradient boosting with Poisson loss, 46 features, one model per store-article series (store 2250 opened on 26.02.2025 and uses a pooled model).
- **Split:** training until 28.02.2025, validation year 01.03.2024 to 28.02.2025 for choices, test year 01.03.2025 to 28.02.2026, used once.
- **Leakage:** every forecast uses only information available on its origin day. This is checked in tests.

## MLflow

Experiments are stored in the SQLite file `mlruns/mlflow.db`. Open the interface with:

```bash
.venv/bin/mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

Week 5 experiments:

| Experiment | Content |
|---|---|
| `week5_drift_detection` | Evaluation of the drift monitor |
| `week5_backtesting_retraining_t3` | One run per retraining strategy, plus the chosen one |
| `week5_crisis_mitigation` | Drift and decay of the unchanged models, one run per repair candidate, and a summary run for the chosen repair |

Each Week 5 notebook cell that logs to MLflow first removes the earlier runs of its own experiment (soft delete), so rerunning the notebook does not create duplicates.

## Dashboard

```bash
make app
```

The sidebar "View" has four pages: demand clusters (Week 2), demand forecast (Week 3), store-article forecast T+3 (Week 4) and live forecast (Week 5). Each page reads the files written by its notebooks and shows an error message with the notebook to run if a file is missing. Data folders can be overridden with the environment variables `CLUSTER_DIR`, `FORECAST_DIR` and `LOCAL_DIR`.

## Tests

```bash
make test
```

The tests run on small synthetic data, so they need none of the real tables. They cover, among others, the audit helpers, the live forecast, the drift monitor, the backtesting loop (including the absence of leakage) and the crisis pipeline (same features as Week 4, causal recalibration, the choice rule, the bootstrap).

## Limitations

- One validation year and one test year. Differences of about one point of WMAPE are within the noise.
- Part 3 uses only the 3 hardest series, chosen with a Week 4 test-year number. The result is not an average over all 15 series.
- The crisis is one year of unknown cause. The 91-day selection window is short and noisy, and round 2 of the repair candidates is optimistic.
- Weekly retraining does not remove the under-forecasting in the crisis year. Recalibration lowers BIAS but costs WMAPE.
- The drift score does not predict the forecast error, and the monitor reacts with a delay. A BIAS alert is kept in the dashboard as the earlier signal.
- Only the inputs are monitored, not the relation between inputs and sales. Store 2250 has no year-ago window and is not covered by the drift monitor.
- Retraining does not address one-off misses such as promotion starts and holidays.