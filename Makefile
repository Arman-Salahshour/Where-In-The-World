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
HEAD        := output/baselines/country_mlp.pt

.DEFAULT_GOAL := all
.PHONY: all lint format test run data embeddings baselines baselines-dummy explain docker clean \
	explain-ids faithfulness sanity cues

all: lint test data embeddings baselines run

$(STAMP): pyproject.toml
	@$(PY) -c 'import sys; sys.exit(sys.version_info < (3, 10) and "Python >= 3.10 needed, e.g. make PY=python3.11")'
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

# make run: contract demo, then the results table (A placeholder + W1 baselines) and one
# test image as a world map with a heatmap (output/results/, output/figures/world_map_<id>.png)
run: $(HEAD) | $(STAMP)
	mkdir -p output
	$(PYTHON) -m g07.contract_demo
	$(PYTHON) scripts/run_results.py

# Docker usage
docker:
	docker run --rm -v "$(CURDIR)":/work -w /work pytorch/pytorch:latest make all

clean:
	rm -rf $(VENV) .pytest_cache .ruff_cache *.egg-info src/*.egg-info
	find output -mindepth 1 ! -name .gitkeep -delete

# W1: CPU baselines on the stored A1 embeddings (or synthetic data with baselines-dummy).
# BASELINE_ARGS: mini-batches + early stopping (E2 in notebooks/04_explain.ipynb).
# File target: retrains only when the embeddings change; make -B baselines forces it.
BASELINE_ARGS ?= --batch-size 256 --epochs 100 --early-stopping --patience 10
baselines: $(HEAD)
$(HEAD): $(EMBEDDINGS) | $(STAMP)
	$(PYTHON) scripts/run_baselines.py $(BASELINE_ARGS)

baselines-dummy: | $(STAMP)
	$(PYTHON) scripts/run_baselines.py --dummy

# tables and plots of the location models from output/location/runs.csv
location-report: | $(STAMP)
	$(PYTHON) scripts/location_report.py

# B1: saliency heatmaps, deletion/insertion curves and DINO cue boxes for N_EXPLAIN images.
# Builds data, embeddings and the head first if needed; GPU recommended. Output: output/explain/
N_EXPLAIN ?= 5
explain: $(HEAD) | $(STAMP)
	$(PYTHON) scripts/run_explain.py --n-images $(N_EXPLAIN)

# A3-A7: explainability on the fixed subset of test images (GPU; on Fox: scripts/explain_job.sh).
# EXPLAIN_EMBEDDINGS: the embeddings the head was trained on, e.g. the shared 500k ones.
EXPLAIN_EMBEDDINGS ?= $(EMBEDDINGS)
explain-ids: | $(STAMP)
	$(PYTHON) scripts/select_explain_ids.py --embeddings $(EXPLAIN_EMBEDDINGS)

faithfulness: | $(STAMP)
	$(PYTHON) scripts/run_faithfulness.py

sanity: | $(STAMP)
	$(PYTHON) scripts/run_sanity.py

cues: | $(STAMP)
	$(PYTHON) scripts/run_cues.py
