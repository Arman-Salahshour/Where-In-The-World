#!/bin/bash
#SBATCH --job-name=country_classifier
#SBATCH --account=ec674
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00

# Train the country classifier on the train embeddings on one Fox GPU.
#
#   sbatch scripts/location/model/train_country_classifier.sbatch [options]
#
# Run it from the repo root. The options go on to train_country_classifier.py, for example
# "--balance 0 --output-dir output/location/country_classifier_balance0 --no-log" for a check
# that must not overwrite the main run. N_TRAIN sets the number of train images (default 4M).
# The host needs about 4 copies of the embeddings (8 GB each for 4M images), hence 64 GB for 4M.

set -euo pipefail

module purge
module load JupyterLab/4.2.5-GCCcore-13.3.0
source /projects/ec674/venvs/in5310h26/bin/activate
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"

python scripts/location/model/train_country_classifier.py \
    --n-train "${N_TRAIN:-4000000}" --tag fox "$@"