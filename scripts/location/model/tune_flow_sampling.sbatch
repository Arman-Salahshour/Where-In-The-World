#!/bin/bash
#SBATCH --job-name=g07-flow-sampling
#SBATCH --account=ec674
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

# Tune steps, guidance and samples of the final flow matching network (needs its model.pt).
# Run from the repo root: sbatch scripts/location/model/tune_flow_sampling.sbatch
set -euo pipefail

module load Python/3.11.5-GCCcore-13.2.0
export OUTPUT_DIR="${OUTPUT_DIR:-/fp/projects01/ec674/jannikr/large/output}"

.venv/bin/python scripts/location/model/tune_flow_sampling.py "$@"
