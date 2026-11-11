# Entry point for the course: a plain `make` sets up its own environment, then lints and tests.
# The data steps (embeddings, splits) run on Fox and are not part of `all` (see README).
#
# The venv is created with --system-site-packages, so inside the pytorch/pytorch image the preinstalled
# torch is reused and only missing packages are downloaded.
#
# Sections: shared, location prediction (Jannik), OCR and masking (Wout), explainability (Arman).

# ---------------------------------------------------------------------------------------------
# Shared: environment, checks, data, cleanup
# ---------------------------------------------------------------------------------------------

PY      ?= python3
VENV    := .venv
PYTHON  := $(VENV)/bin/python
STAMP   := $(VENV)/.installed

# Embeddings come from scripts/data/embed_shards.sbatch, the splits from scripts/data/make_splits.py
N_TRAIN ?= 100000
SPLITS_FILE := output/embeddings/splits.parquet
# The trained country head. The location part makes it (make baselines), the results demo and the
# explainability targets read it.
HEAD        := output/baselines/country_mlp.pt

.DEFAULT_GOAL := all
.PHONY: all lint format test run docker clean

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

# make run: contract demo, then the results table (kNN + W1 baselines) and one
# test image as a world map with a heatmap (output/results/, output/figures/world_map_<id>.png)
run: $(HEAD) | $(STAMP)
	mkdir -p output
	$(PYTHON) scripts/run_results.py --n-train $(N_TRAIN)

# Docker usage
docker:
	docker run --rm -v "$(CURDIR)":/work -w /work pytorch/pytorch:latest make all

clean:
	rm -rf $(VENV) .pytest_cache .ruff_cache *.egg-info src/*.egg-info
	find output -mindepth 1 ! -name .gitkeep -delete

# ---------------------------------------------------------------------------------------------
# Location prediction (Jannik): models on the stored GeoCLIP embeddings, run log, report
# ---------------------------------------------------------------------------------------------
# One script and one target per model, so each model is tuned on its own. The targets are file
# targets: they retrain only when the splits change, make -B <target> forces it. Every model writes
# into its own folder output/location/<model>/ (model, learning curve, results, errors). The runs
# for the full data and the data study are made on Fox, see scripts/location/model/*.sbatch.

.PHONY: location coordinate_regressor classifier knn vmf_head flow_matching baselines location-report

# All location models.
location: coordinate_regressor classifier knn vmf_head flow_matching

# The coordinate regressor. Settings: REGRESSOR_ARGS, for example "--width 1024 --depth 3".
REGRESSOR      := output/location/coordinate_regressor/model.pt
REGRESSOR_ARGS ?= --n-train $(N_TRAIN)
coordinate_regressor: $(REGRESSOR)
$(REGRESSOR): $(SPLITS_FILE) | $(STAMP)
	$(PYTHON) scripts/location/model/train_coordinate_regressor.py $(REGRESSOR_ARGS)


# The country classifier. Settings: CLASSIFIER_ARGS, for example "--balance 0".
CLASSIFIER      := output/location/country_classifier/model.pt
CLASSIFIER_ARGS ?= --n-train $(N_TRAIN)
classifier: $(CLASSIFIER)
$(CLASSIFIER): $(SPLITS_FILE) | $(STAMP)
	$(PYTHON) scripts/location/model/train_country_classifier.py $(CLASSIFIER_ARGS)

# The kNN model has nothing to train and no model file, so its target is the results file.
KNN      := output/location/knn/results.json
KNN_ARGS ?= --n-train $(N_TRAIN)
knn: $(KNN)
$(KNN): $(SPLITS_FILE) | $(STAMP)
	$(PYTHON) scripts/location/model/train_knn.py $(KNN_ARGS)

# The vMF head. Settings: VMF_HEAD_ARGS, for example "--k 3 --width 1024".
VMF_HEAD      := output/location/vmf_head/model.pt
VMF_HEAD_ARGS ?= --n-train $(N_TRAIN)
vmf_head: $(VMF_HEAD)
$(VMF_HEAD): $(SPLITS_FILE) | $(STAMP)
	$(PYTHON) scripts/location/model/train_vmf_head.py $(VMF_HEAD_ARGS)

# The flow matching model. Settings: FLOW_ARGS, for example "--depth 8 --guidance 2". A full run
# needs a GPU, see train_flow_matching.sbatch.
FLOW      := output/location/flow_matching/model.pt
FLOW_ARGS ?= --n-train $(N_TRAIN)
flow_matching: $(FLOW)
$(FLOW): $(SPLITS_FILE) | $(STAMP)
	$(PYTHON) scripts/location/model/train_flow_matching.py $(FLOW_ARGS)

# The old country head (read by run and explain), still made by run_baselines.py. It gets
# its own target when it is retired.
# BASELINE_ARGS: mini-batches + early stopping (E2 in notebooks/04_explain.ipynb).
BASELINE_ARGS ?= --n-train $(N_TRAIN) --batch-size 256 --epochs 100 --early-stopping --patience 10
baselines: $(HEAD)
$(HEAD): $(SPLITS_FILE) | $(STAMP)
	$(PYTHON) scripts/location/run_baselines.py $(BASELINE_ARGS)

# tables and plots of the models that still write to the shared log output/location/runs.csv
location-report: | $(STAMP)
	$(PYTHON) scripts/location/location_report.py

# ---------------------------------------------------------------------------------------------
# OCR and masking (Wout)
# ---------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------
# Explainability (Arman)
# ---------------------------------------------------------------------------------------------

.PHONY: explain explain-ids faithfulness sanity cues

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