#!/bin/bash
#SBATCH --job-name=g07-coordinate-regressor
#SBATCH --account=ec674
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out

# Train the coordinate regressor on the train embeddings on one Fox GPU.
#
#   sbatch scripts/location/model/train_coordinate_regressor.sbatch [options]
#
# Run it from the repo root. The options go on to train_coordinate_regressor.py, for example
# "--epochs 80 --output-dir $OUTPUT_DIR/location/coordinate_regressor/tuning_epochs/epochs80".
# N_TRAIN sets the number of train images (default 4M).
set -euo pipefail
module load Python/3.11.5-GCCcore-13.2.0
export OUTPUT_DIR="${OUTPUT_DIR:-/fp/projects01/ec674/jannikr/large/output}"

.venv/bin/python scripts/location/model/train_coordinate_regressor.py \
    --n-train "${N_TRAIN:-4000000}" "$@"