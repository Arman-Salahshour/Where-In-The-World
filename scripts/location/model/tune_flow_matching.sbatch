#!/bin/bash
#SBATCH --job-name=g07-flow-tune
#SBATCH --account=ec674
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out

# Tune the training of the flow matching model on 500k train images, one setting at a time.
# Run from the repo root: sbatch scripts/location/model/tune_flow_matching.sbatch
# Arguments go to the script. To split the sweep over several jobs, give --settings and chain the
# jobs with --start, for example:
#   sbatch scripts/location/model/tune_flow_matching.sbatch --settings lr weight_decay beta
# tune_flow_matching.py writes tuning.csv after every run, so a stopped job keeps its results.
set -euo pipefail

module load Python/3.11.5-GCCcore-13.2.0
export OUTPUT_DIR="${OUTPUT_DIR:-/fp/projects01/ec674/jannikr/large/output}"

.venv/bin/python scripts/location/model/tune_flow_matching.py "$@"
