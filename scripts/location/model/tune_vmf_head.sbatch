#!/bin/bash
#SBATCH --job-name=g07-vmf-head-tune
#SBATCH --account=ec674
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

# Tune the vMF head one setting at a time on 500k train images on one Fox GPU.
# Run from the repo root: sbatch scripts/location/model/tune_vmf_head.sbatch
# Arguments go to the script, for example --n-train 50000 or --settings k kappa_max.
set -euo pipefail

module load Python/3.11.5-GCCcore-13.2.0
export OUTPUT_DIR="${OUTPUT_DIR:-/fp/projects01/ec674/jannikr/large/output}"

.venv/bin/python scripts/location/model/tune_vmf_head.py "$@"
