# Kaufland Czech fruit & vegetable demand forecasting

End-to-end data science track: market research, data audit and consolidation,
clustering, demand forecasting, deployment and monitoring.

## Quick start

```bash
make install        # venv + dependencies + Jupyter kernel
# copy the 7 parquet files into data/raw/, then:
make check-data
make notebook       # open notebooks/01_eda_and_data_prep.ipynb
make data           # rebuild data/processed/consolidated.parquet without the notebook
make test           # run the unit tests (needs: make install-dev)
```

Raw data is never committed (see `.gitignore`) and never edited.
To point the notebook at another folder: `DATA_DIR=/path/to/parquet jupyter lab`.

## Layout

| Path | Purpose |
|---|---|
| `data/raw/` | the 7 original parquet files (read-only) |
| `data/processed/` | `consolidated.parquet` (Week 1 deliverable) |
| `notebooks/` | `01_eda_and_data_prep.ipynb` |
| `src/load.py` | reads raw tables, normalises column names and date dtypes |
| `src/audit.py` | audit helpers (overview, overlaps, interval lookup, legal closure calendar) |
| `src/build_dataset.py` | joins, cleaning, flags, validation; `python -m src.build_dataset` writes the parquet |
| `tests/` | rule-level tests on a tiny hand-made dataset (`make test`) |
| `docs/market_research.md` | copy of the Part 1 text |

## Status

- [x] Week 1, Day 1: market research (Part 1)
- [x] Week 1, Day 2: data understanding (Part 2, first half)
- [x] Week 1, Day 3: joins, cleaning, validation, `consolidated.parquet` (`make data` or notebook section 2.6-2.8)
- [x] Week 1, Day 4-5: EDA, anomalies
