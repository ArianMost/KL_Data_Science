.DEFAULT_GOAL := help
.PHONY: help venv install install-ml install-app app install-dev download data notebook lint format test clean clean-data crisis-check crisis-data crisis-report crisis-decay crisis-mitigate

PYTHON ?= python3
VENV   ?= .venv
BIN    := $(VENV)/bin
RAW    := data/raw
PROC   := data/processed
CRISIS_RAW  ?= data/crisis/raw
CRISIS_PROC ?= data/crisis/processed

# Set this to wherever the course provides the data, e.g.
#   make download DATA_URL=https://.../kaufland_data.zip
# (zip containing the 7 parquet files, or a single .parquet per call)
DATA_URL ?=

help: ## Show available commands
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

venv: ## Create the virtual environment
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip

install: venv ## Install project + Jupyter (Week 1)
	$(BIN)/pip install -e ".[notebook]"
	$(BIN)/python -m ipykernel install --user --name kaufland --display-name "Python (kaufland)"

install-ml: ## Add ML libraries (later weeks)
	$(BIN)/pip install -e ".[ml]"

install-app: ## Add Streamlit + Plotly (Week 2 dashboard)
	$(BIN)/pip install -e ".[ml,app]"

install-dev: ## Add pytest and ruff
	$(BIN)/pip install -e ".[dev]"

download: ## Download raw data into data/raw (needs DATA_URL=...)
	@test -n "$(DATA_URL)" || (echo "Set DATA_URL, e.g. make download DATA_URL=https://..." && exit 1)
	mkdir -p $(RAW)
	curl -fL "$(DATA_URL)" -o $(RAW)/download.tmp
	@if file $(RAW)/download.tmp | grep -qi zip; then \
		unzip -o $(RAW)/download.tmp -d $(RAW) && rm $(RAW)/download.tmp; \
	else \
		echo "Not a zip; saved as $(RAW)/download.tmp, rename it to the right .parquet name."; \
	fi

check-data: ## Verify the 7 expected raw files exist
	@for f in articles lifecycle opening_times prices promotions sales stores; do \
		test -f $(RAW)/$$f.parquet && echo "ok       $$f.parquet" || echo "MISSING  $$f.parquet"; \
	done

data: ## Build data/processed/consolidated.parquet (needs src/build_dataset.py)
	mkdir -p $(PROC)
	$(BIN)/python -m src.build_dataset

crisis-check: ## Week 5 bonus: compare the new raw tables with the original ones
	$(BIN)/python -m src.crisis_check --orig $(RAW) --new $(CRISIS_RAW)

crisis-data: ## Week 5 bonus: build data/crisis/processed/consolidated.parquet (original untouched)
	mkdir -p $(CRISIS_PROC)
	$(BIN)/python -m src.crisis_build --orig $(RAW) --new $(CRISIS_RAW) \
		--out $(CRISIS_PROC)/consolidated.parquet --old-consolidated $(PROC)/consolidated.parquet

crisis-report: ## Week 5 bonus: report on the built crisis dataset without rebuilding
	$(BIN)/python -m src.crisis_build --report-only --out $(CRISIS_PROC)/consolidated.parquet --old-consolidated $(PROC)/consolidated.parquet

crisis-decay: ## Week 5 bonus: drift and model decay on the crisis year (saved Week 4 models, unchanged)
	$(BIN)/python -m src.crisis_decay --old $(PROC)/consolidated.parquet --new $(CRISIS_PROC)/consolidated.parquet --part1 $(PROC)/week4 --out $(CRISIS_PROC)

crisis-mitigate: ## Week 5 bonus: choose and score a repair (recalibration, retraining) on the crisis year
	$(BIN)/python -m src.crisis_mitigate --part1 $(PROC)/week4 --crisis $(CRISIS_PROC) $(ARGS)

notebook: ## Start JupyterLab
	$(BIN)/jupyter lab notebooks/

lint: ## Lint with ruff
	$(BIN)/ruff check src

format: ## Format with ruff
	$(BIN)/ruff format src

test: ## Run tests
	$(BIN)/pytest

clean: ## Remove caches and build artifacts
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache *.egg-info .ipynb_checkpoints

clean-data: ## Remove processed data (raw data is kept)
	rm -rf $(PROC)/*

app: ## Run the Week 2 Streamlit dashboard
	$(BIN)/streamlit run app.py