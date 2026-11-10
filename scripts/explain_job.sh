#!/bin/bash
# GPU job on Fox for the explainability scripts. Activate the venv first, the job inherits it.
#
#   sbatch scripts/explain_job.sh scripts/run_faithfulness.py --n-images 64
#   sbatch scripts/explain_job.sh scripts/run_faithfulness.py
#   sbatch scripts/explain_job.sh scripts/run_sanity.py
#   sbatch scripts/explain_job.sh scripts/run_cues.py
#
# The log is written to explain-<job id>.out in the folder sbatch was called from.

#SBATCH --job-name=explain
#SBATCH --account=ec674
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=explain-%j.out

set -euo pipefail
nvidia-smi --query-gpu=name,memory.total --format=csv
python "$@"
