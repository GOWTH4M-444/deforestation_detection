.PHONY: help setup run auth check docker-build docker-run clean
.DEFAULT_GOAL := help

PYTHON ?= python3
VENV   ?= .venv
BIN    := $(VENV)/bin
PORT   ?= 8501

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  make %-14s %s\n", $$1, $$2}'

$(BIN)/streamlit: requirements.txt
	$(PYTHON) -m venv $(VENV)
	$(BIN)/python -m pip install --upgrade pip
	$(BIN)/python -m pip install -r requirements.txt
	@touch $(BIN)/streamlit

setup: $(BIN)/streamlit ## Create .venv and install dependencies

run: setup ## Start the dashboard (default http://localhost:8501)
	$(BIN)/streamlit run app.py --server.port $(PORT)

auth: setup ## One-time Google Earth Engine login (opens a browser)
	$(BIN)/earthengine authenticate

check: setup ## Verify packages import and Earth Engine access works
	$(BIN)/python check_env.py

docker-build: ## Build the Docker image
	docker build -t s2-deforestation .

docker-run: ## Run in Docker (mounts ./data and your Earth Engine credentials)
	docker run --rm -p $(PORT):8501 -v "$(CURDIR)/data:/app/data" -v "$(HOME)/.config/earthengine:/root/.config/earthengine:ro" -e EE_PROJECT="$(EE_PROJECT)" s2-deforestation

clean: ## Remove the virtual environment and caches
	rm -rf $(VENV) __pycache__
