#!/bin/bash
#SBATCH --job-name=g07-knn-tune
#SBATCH --account=ec674
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

# Tune the kNN model on val with the train embeddings on one Fox GPU.
#
#   sbatch scripts/location/model/tune_knn.sbatch [options]
#
# Run it from the repo root. The options go on to tune_knn.py. N_TRAIN sets the number of train
# images (default 4M). The result is in $OUTPUT_DIR/location/knn/tuning/.
set -euo pipefail
module load Python/3.11.5-GCCcore-13.2.0
export OUTPUT_DIR="${OUTPUT_DIR:-/fp/projects01/ec674/jannikr/large/output}"

.venv/bin/python scripts/location/model/tune_knn.py \
    --n-train "${N_TRAIN:-4000000}" "$@"
