#!/bin/bash
#SBATCH --job-name=g07-flow
#SBATCH --account=ec674
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

# Train the flow matching model on the train embeddings on one Fox GPU.
# Run from the repo root: sbatch scripts/location/model/train_flow_matching.sbatch
# N_TRAIN sets the number of train images (default 4M), other arguments go to the script.
set -euo pipefail

module load Python/3.11.5-GCCcore-13.2.0
export OUTPUT_DIR="${OUTPUT_DIR:-/fp/projects01/ec674/jannikr/large/output}"

.venv/bin/python scripts/location/model/train_flow_matching.py --n-train "${N_TRAIN:-4000000}" "$@"
