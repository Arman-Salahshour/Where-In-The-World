# Entry point for the course: a plain `make` sets up its own environment, then lints and tests.
# The data steps (embeddings, splits) run on Fox and are not part of `all` (see README).
#
# The venv is created with --system-site-packages, so inside the pytorch/pytorch image the preinstalled
# torch is reused and only missing packages are downloaded.

PY      ?= python3
VENV    := .venv
PYTHON  := $(VENV)/bin/python
STAMP   := $(VENV)/.installed

# Embeddings come from scripts/data/embed_shards.sbatch, the splits from scripts/data/make_splits.py
N_TRAIN ?= 100000
SPLITS_FILE := output/embeddings/splits.parquet
HEAD        := output/baselines/country_mlp.pt

.DEFAULT_GOAL := all
.PHONY: all lint format test run baselines explain docker clean location-report \
        explain-ids faithfulness sanity cues

all: lint test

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

# The splits are never built here: run the embedding jobs and make_splits.py first (see README).
$(SPLITS_FILE):
	@echo "missing $(SPLITS_FILE): run the embedding jobs and make_splits.py first"; exit 1

# make run: contract demo, then the results table (A placeholder + W1 baselines) and one
# test image as a world map with a heatmap (output/results/, output/figures/world_map_<id>.png)
run: $(HEAD) | $(STAMP)
	mkdir -p output
	$(PYTHON) -m g07.contract_demo
	$(PYTHON) scripts/run_results.py --n-train $(N_TRAIN)

# Docker usage
docker:
	docker run --rm -v "$(CURDIR)":/work -w /work pytorch/pytorch:latest make all

clean:
	rm -rf $(VENV) .pytest_cache .ruff_cache *.egg-info src/*.egg-info
	find output -mindepth 1 ! -name .gitkeep -delete

# W1: CPU baselines on the stored GeoCLIP embeddings.
# BASELINE_ARGS: mini-batches + early stopping (E2 in notebooks/04_explain.ipynb).
# File target: retrains only when the splits change; make -B baselines forces it.
BASELINE_ARGS ?= --n-train $(N_TRAIN) --batch-size 256 --epochs 100 --early-stopping --patience 10
baselines: $(HEAD)
$(HEAD): $(SPLITS_FILE) | $(STAMP)
	$(PYTHON) scripts/location/run_baselines.py $(BASELINE_ARGS)

# tables and plots of the location models from output/location/runs.csv
location-report: | $(STAMP)
	$(PYTHON) scripts/location/location_report.py

# B1: saliency heatmaps, deletion/insertion curves and DINO cue boxes for N_EXPLAIN images.
# Needs the splits and the head first; GPU recommended. Output: output/explain/
N_EXPLAIN ?= 5
explain: $(HEAD) | $(STAMP)
	$(PYTHON) scripts/run_explain.py --n-images $(N_EXPLAIN)

# A3-A7: explainability on the fixed subset of test images (GPU; on Fox: scripts/explain_job.sh).
explain-ids: | $(STAMP)
	$(PYTHON) scripts/select_explain_ids.py

faithfulness: | $(STAMP)
	$(PYTHON) scripts/run_faithfulness.py

sanity: | $(STAMP)
	$(PYTHON) scripts/run_sanity.py

cues: | $(STAMP)
	$(PYTHON) scripts/run_cues.py