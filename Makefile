# Entry point for the course: a plain `make` sets up its own environment and runs everything.
# D1 stage: tests plus the contract demo. Later milestones add their steps to `all`.
#
# The venv is created with --system-site-packages, so inside the pytorch/pytorch image the preinstalled
# torch is reused and only missing packages are downloaded.

PY      ?= python3
VENV    := .venv
PYTHON  := $(VENV)/bin/python
STAMP   := $(VENV)/.installed

# Sample size: tiny by default. Rebuild with another size: make -B data N_TRAIN=4000 N_VAL=1000 N_TEST=1000
N_TRAIN ?= 100
N_VAL   ?= 25
N_TEST  ?= 25
SEED    ?= 42
SHARDS  ?= 00
BATCH_SIZE ?= 64
SPLITS_FILE := input/osv5m/images/sample/splits.parquet
EMBEDDINGS  := output/embeddings/geoclip.npz

.DEFAULT_GOAL := all
.PHONY: all lint format test run data embeddings baselines baselines-dummy docker clean

all: lint test data embeddings run

$(STAMP): pyproject.toml
	$(PY) -m venv --system-site-packages $(VENV)
	$(PYTHON) -m pip install --quiet -e ".[dev]"
	touch $(STAMP)

lint: $(STAMP)
	$(VENV)/bin/ruff check .
	$(VENV)/bin/ruff format --check .

format: $(STAMP)
	$(VENV)/bin/ruff check --fix .
	$(VENV)/bin/ruff format .

test: $(STAMP)
	$(PYTHON) -m pytest -q

# make data: seeded sample from the Hub into input/ (only the needed bytes)
# make embeddings: frozen GeoCLIP embeddings of that sample into output/ (interfaces.EmbeddingSet)
# File targets: each runs only if its output is missing or older than its input.
data: $(SPLITS_FILE)
$(SPLITS_FILE): | $(STAMP)
	$(PYTHON) scripts/make_sample.py --n-train $(N_TRAIN) --n-val $(N_VAL) --n-test $(N_TEST) \
		--seed $(SEED) --shards $(SHARDS)

embeddings: $(EMBEDDINGS)
$(EMBEDDINGS): $(SPLITS_FILE) | $(STAMP)
	$(PYTHON) scripts/embed.py --batch-size $(BATCH_SIZE)

run: $(STAMP)
	mkdir -p output
	$(PYTHON) -m g07.contract_demo

# Docker usage
docker:
	docker run --rm -v "$(CURDIR)":/work -w /work pytorch/pytorch:latest make all

clean:
	rm -rf $(VENV) .pytest_cache .ruff_cache *.egg-info src/*.egg-info
	find output -mindepth 1 ! -name .gitkeep -delete

# W1: CPU baselines; use already-generated A1 embeddings or synthetic fallback.
baselines:
	$(PY) scripts/run_baselines.py

baselines-dummy:
	$(PY) src/run_baselines.py --dummy
